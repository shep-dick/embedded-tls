//! A small DTLS 1.3 server and an in-memory datagram link, to test the client end to end.
//!
//! The server writes its handshake messages by hand, from RFC 8446 and RFC 9147, rather than
//! with the client's encoders, so that message formats are checked from both sides. It shares
//! the key schedule and the record protection with the client, so a mistake made the same way
//! on both sides of those would go unnoticed here: that needs another implementation.

use std::sync::{Arc, Mutex};
use std::time::Duration;
use std::vec::Vec as StdVec;

use embassy_crypto::p256::{PublicKey, SecretKey};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use super::handshake::{
    self, FragmentOutcome, HANDSHAKE_HEADER_LEN, Reassembler, RecordNumber,
    TLS_HANDSHAKE_HEADER_LEN,
};
use super::key_schedule::{self, KeySchedule};
use super::record::{self, ContentType, Epoch, RawRecord};
use super::*;
use crate::config::{Aes128GcmSha256, InsecureNoVerify, PrivateKey, TlsConfig};
use crate::crypto::{TlsHash, certificate_verify_message};

const DTLS12: u16 = 0xfefd;
const DTLS13: u16 = 0xfefc;
const SECP256R1: u16 = 23;
const ECDSA_SECP256R1_SHA256: u16 = 0x0403;
const HRR_RANDOM: [u8; 32] = [
    0xCF, 0x21, 0xAD, 0x74, 0xE5, 0x9A, 0x61, 0x11, 0xBE, 0x1D, 0x8C, 0x02, 0x1E, 0x65, 0xB8, 0x91,
    0xC2, 0xA2, 0x11, 0x16, 0x7A, 0xBB, 0x8C, 0x5E, 0x07, 0x9E, 0x09, 0xE2, 0xC8, 0xA8, 0x33, 0x9C,
];
const COOKIE: &[u8] = b"a cookie from the test server";

// ---------------------------------------------------------------------------------------------
// The link

/// Which way a datagram goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Direction {
    ToServer,
    ToClient,
}

/// What the link does with a datagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    Pass,
    Drop,
    /// Deliver it twice.
    Duplicate,
    /// Deliver a copy with its last byte changed, then the datagram itself.
    Tamper,
}

/// Decides what happens to a datagram: its direction, its index in that direction, its bytes.
type Filter = Box<dyn FnMut(Direction, usize, &[u8]) -> Action + Send>;

/// What crossed the link, for assertions.
#[derive(Default)]
pub(super) struct Log {
    pub(super) to_server: StdVec<StdVec<u8>>,
    pub(super) to_client: StdVec<StdVec<u8>>,
    pub(super) dropped: usize,
}

pub(super) struct LinkState {
    filter: Filter,
    pub(super) log: Log,
}

/// One end of the in-memory link.
pub(super) struct End {
    direction: Direction,
    state: Arc<Mutex<LinkState>>,
    tx: UnboundedSender<StdVec<u8>>,
    rx: UnboundedReceiver<StdVec<u8>>,
    /// The receive timeout, as a socket's: `recv` fails with `TimedOut` after it.
    timeout: Option<Duration>,
}

impl End {
    /// Give this end a receive timeout.
    pub(super) fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    fn deliver(&self, datagram: &[u8]) {
        let mut state = self.state.lock().unwrap();
        let state = &mut *state;
        let log = match self.direction {
            Direction::ToServer => &mut state.log.to_server,
            Direction::ToClient => &mut state.log.to_client,
        };
        let index = log.len();
        log.push(datagram.to_vec());
        match (state.filter)(self.direction, index, datagram) {
            Action::Pass => {
                let _ = self.tx.send(datagram.to_vec());
            }
            Action::Drop => state.log.dropped += 1,
            Action::Duplicate => {
                let _ = self.tx.send(datagram.to_vec());
                let _ = self.tx.send(datagram.to_vec());
            }
            Action::Tamper => {
                let mut bad = datagram.to_vec();
                *bad.last_mut().unwrap() ^= 1;
                let _ = self.tx.send(bad);
                let _ = self.tx.send(datagram.to_vec());
            }
        }
    }
}

impl DatagramSocket for End {
    type Error = std::io::Error;

    async fn send(&mut self, datagram: &[u8]) -> Result<(), Self::Error> {
        self.deliver(datagram);
        Ok(())
    }

    async fn recv(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        let received = match self.timeout {
            Some(timeout) => tokio::time::timeout(timeout, self.rx.recv())
                .await
                .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))?,
            None => self.rx.recv().await,
        };
        let datagram = received
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::ConnectionReset))?;
        let len = datagram.len().min(buf.len());
        buf[..len].copy_from_slice(&datagram[..len]);
        Ok(len)
    }
}

/// A link that treats each datagram as `filter` says, and logs everything.
pub(super) fn link(
    filter: impl FnMut(Direction, usize, &[u8]) -> Action + Send + 'static,
) -> (End, End, Arc<Mutex<LinkState>>) {
    let state = Arc::new(Mutex::new(LinkState {
        filter: Box::new(filter),
        log: Log::default(),
    }));
    let (to_server_tx, to_server_rx) = unbounded_channel();
    let (to_client_tx, to_client_rx) = unbounded_channel();
    let client = End {
        direction: Direction::ToServer,
        state: state.clone(),
        tx: to_server_tx,
        rx: to_client_rx,
        timeout: None,
    };
    let server = End {
        direction: Direction::ToClient,
        state: state.clone(),
        tx: to_client_tx,
        rx: to_server_rx,
        timeout: None,
    };
    (client, server, state)
}

/// A link that passes everything.
pub(super) fn clean_link() -> (End, End, Arc<Mutex<LinkState>>) {
    link(|_, _, _| Action::Pass)
}

// ---------------------------------------------------------------------------------------------
// The server

/// What the server does beyond a plain handshake.
#[derive(Clone, Copy)]
pub(super) struct ServerOptions {
    /// Answer the first `ClientHello` with a `HelloRetryRequest` carrying a cookie.
    pub(super) retry: bool,
    /// The largest datagram the server sends.
    pub(super) mtu: usize,
    /// Send a `NewSessionTicket` after the handshake, and wait for its ACK.
    pub(super) ticket: bool,
    /// Ask the client to update its keys after echoing this many messages.
    pub(super) key_update_after: Option<usize>,
    /// Retransmission timeout of the server's flights.
    pub(super) timeout: Duration,
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            retry: false,
            mtu: 1200,
            ticket: false,
            key_update_after: None,
            timeout: Duration::from_millis(40),
        }
    }
}

/// What the server saw, for assertions.
#[derive(Debug, Default)]
pub(super) struct ServerReport {
    pub(super) handshake_done: bool,
    pub(super) echoed: StdVec<StdVec<u8>>,
    pub(super) ticket_acked: bool,
    pub(super) key_update_acked: bool,
    pub(super) client_epochs: StdVec<u64>,
    pub(super) close_notify: bool,
    pub(super) flight_retransmissions: usize,
}

/// A handshake message of ours, in DTLS format with its 12-byte header, and the epoch it goes
/// in.
struct OutMessage {
    epoch: u64,
    bytes: StdVec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pending {
    Ticket,
    KeyUpdate,
}

struct Server<CipherSuite: DtlsCipherSuite> {
    options: ServerOptions,
    socket: End,
    /// The signing key, kept as DER: `PrivateKey` is not `Send`.
    key: StdVec<u8>,
    certificate: StdVec<u8>,
    transcript: CipherSuite::Hash,
    schedule: KeySchedule<CipherSuite>,
    reassembler: Reassembler,
    message_buf: StdVec<u8>,
    next_msg_seq: u16,
    plaintext_seq: u64,
    retried: bool,
    write_handshake: Option<Epoch<CipherSuite>>,
    write_application: Option<Epoch<CipherSuite>>,
    read: StdVec<Epoch<CipherSuite>>,
    /// Our current flight, kept for retransmission until the peer answers it.
    flight: StdVec<OutMessage>,
    /// Record numbers of our post-handshake flight, to match ACKs.
    pending_records: StdVec<RecordNumber>,
    pending: Option<Pending>,
    connected: bool,
    report: ServerReport,
}

impl<CipherSuite: DtlsCipherSuite> Server<CipherSuite> {
    fn new(options: ServerOptions, socket: End) -> Self {
        let key_der = pem_parser::pem_to_der(include_str!("../../tests/data/server-key.pem"));
        let certificate = pem_parser::pem_to_der(include_str!("../../tests/data/server-cert.pem"));
        Self {
            options,
            socket,
            key: key_der,
            certificate,
            transcript: CipherSuite::Hash::new(),
            schedule: KeySchedule::new(),
            reassembler: Reassembler::new(),
            message_buf: vec![0; 4096],
            next_msg_seq: 0,
            plaintext_seq: 0,
            retried: false,
            write_handshake: None,
            write_application: None,
            read: StdVec::new(),
            flight: StdVec::new(),
            pending_records: StdVec::new(),
            pending: None,
            connected: false,
            report: ServerReport::default(),
        }
    }

    async fn run(mut self) -> ServerReport {
        let mut buf = vec![0u8; 4096];
        let mut timeout = self.options.timeout;
        loop {
            let received = tokio::time::timeout(timeout, self.socket.recv(&mut buf)).await;
            match received {
                Err(_) => {
                    if self.flight.is_empty() {
                        continue;
                    }
                    // Nothing came: retransmit, backing off.
                    self.report.flight_retransmissions += 1;
                    if self.report.flight_retransmissions > 20 {
                        return self.report;
                    }
                    timeout *= 2;
                    self.send_flight();
                }
                Ok(Err(_)) => return self.report,
                Ok(Ok(len)) => {
                    timeout = self.options.timeout;
                    let datagram = buf[..len].to_vec();
                    match self.on_datagram(datagram) {
                        Ok(true) => {}
                        Ok(false) => return self.report,
                        Err(e) => panic!("test server: {e:?}"),
                    }
                }
            }
        }
    }

    /// Handle one datagram. Returns `false` once the connection is closed.
    fn on_datagram(&mut self, mut datagram: StdVec<u8>) -> Result<bool, TlsError> {
        let mut pos = 0;
        let mut to_ack = StdVec::new();
        while let Some((raw, next)) = record::next_record(&datagram, pos) {
            pos = next;
            match raw {
                RawRecord::Plaintext {
                    content_type,
                    epoch,
                    seq,
                    start,
                    end,
                } => {
                    assert_eq!(epoch, 0, "a plaintext record must be in epoch 0");
                    assert_eq!(&datagram[start - 12..start - 10], &DTLS12.to_be_bytes());
                    let content = datagram[start..end].to_vec();
                    let number = RecordNumber { epoch: 0, seq };
                    if !self.on_content(content_type, number, &content, &mut to_ack)? {
                        return Ok(false);
                    }
                }
                RawRecord::Ciphertext {
                    epoch_bits,
                    long_sequence,
                    header_start,
                    payload_start,
                    end,
                } => {
                    assert!(long_sequence, "the client sends 16-bit sequence numbers");
                    let Some(index) = self
                        .read
                        .iter()
                        .rposition(|e| (e.epoch & 3) as u8 == epoch_bits)
                    else {
                        continue;
                    };
                    let (head, payload) =
                        datagram[header_start..end].split_at_mut(payload_start - header_start);
                    let epoch = &mut self.read[index];
                    let Some(seq) = epoch.unmask_sequence(head, payload, long_sequence) else {
                        continue;
                    };
                    if !epoch.window.is_fresh(seq) {
                        continue;
                    }
                    let Ok((content_type, len)) = epoch.open(seq, head, payload) else {
                        continue;
                    };
                    epoch.window.accept(seq);
                    let number = RecordNumber {
                        epoch: epoch.epoch,
                        seq,
                    };
                    if !self.report.client_epochs.contains(&number.epoch) {
                        self.report.client_epochs.push(number.epoch);
                    }
                    let content = payload[..len].to_vec();
                    if !self.on_content(content_type, number, &content, &mut to_ack)? {
                        return Ok(false);
                    }
                }
            }
        }
        if !to_ack.is_empty() && self.connected {
            self.send_ack(&to_ack);
        }
        Ok(true)
    }

    fn on_content(
        &mut self,
        content_type: ContentType,
        number: RecordNumber,
        content: &[u8],
        to_ack: &mut StdVec<RecordNumber>,
    ) -> Result<bool, TlsError> {
        match content_type {
            ContentType::Handshake => {
                let mut pos = 0;
                while let Some(fragment) = handshake::next_fragment(content, &mut pos)? {
                    let outcome =
                        self.reassembler
                            .add(&fragment, number.epoch, &mut self.message_buf)?;
                    match outcome {
                        FragmentOutcome::Accepted => {
                            if let Some((len, epoch)) = self.reassembler.complete() {
                                self.reassembler.advance();
                                let message = self.message_buf[..len].to_vec();
                                self.on_message(&message, epoch)?;
                            }
                        }
                        FragmentOutcome::Duplicate => {
                            if !self.connected && fragment.msg_type == 1 {
                                // The client did not get our flight.
                                self.send_flight();
                            }
                        }
                        FragmentOutcome::Dropped => {}
                    }
                }
                if number.epoch != 0 {
                    to_ack.push(number);
                }
            }
            ContentType::Ack => {
                assert_ne!(number.epoch, 0, "ACKs are never sent in the clear here");
                let mut acked = StdVec::new();
                handshake::parse_ack(content, |n| acked.push(n))?;
                if !self.pending_records.is_empty()
                    && self.pending_records.iter().all(|r| acked.contains(r))
                {
                    match self.pending.take() {
                        Some(Pending::Ticket) => self.report.ticket_acked = true,
                        Some(Pending::KeyUpdate) => {
                            self.report.key_update_acked = true;
                            // Our own update takes effect once the client confirmed it.
                            let current = self.write_application.as_ref().unwrap();
                            let secret =
                                key_schedule::next_traffic_secret::<CipherSuite>(&current.secret)?;
                            self.write_application = Some(Epoch::new(current.epoch + 1, &secret)?);
                        }
                        None => {}
                    }
                    self.pending_records.clear();
                    self.flight.clear();
                }
            }
            ContentType::ApplicationData => {
                assert!(self.connected, "application data before the handshake");
                assert!(
                    number.epoch >= 3,
                    "application data in epoch {}",
                    number.epoch
                );
                self.report.echoed.push(content.to_vec());
                self.send_record(ContentType::ApplicationData, content);
                if self.options.key_update_after == Some(self.report.echoed.len())
                    && self.pending.is_none()
                {
                    self.start_post_handshake(Pending::KeyUpdate);
                }
            }
            ContentType::Alert => {
                assert_eq!(content, &[1, 0], "only close_notify is expected");
                self.report.close_notify = true;
                self.send_record(ContentType::Alert, &[1, 0]);
                return Ok(false);
            }
            ContentType::ChangeCipherSpec => panic!("DTLS 1.3 has no ChangeCipherSpec"),
        }
        Ok(true)
    }

    fn on_message(&mut self, message: &[u8], epoch: u64) -> Result<(), TlsError> {
        let body = &message[TLS_HANDSHAKE_HEADER_LEN..];
        match message[0] {
            1 => {
                assert_eq!(epoch, 0);
                self.on_client_hello(message, body)
            }
            11 | 15 => panic!("client authentication was not requested"),
            20 => {
                assert_eq!(epoch, 2, "the client Finished goes in epoch 2");
                let hash = self.transcript.clone().finalize();
                assert!(
                    key_schedule::verify_finished::<CipherSuite>(
                        &self.schedule.client_handshake,
                        &hash,
                        body,
                    )?,
                    "the client Finished does not verify"
                );
                self.transcript.update(message);
                self.connected = true;
                self.report.handshake_done = true;
                self.flight.clear();
                // The client's records in epoch 3 and later.
                self.read
                    .push(Epoch::new(3, &self.schedule.client_application)?);
                if self.options.ticket {
                    self.start_post_handshake(Pending::Ticket);
                }
                Ok(())
            }
            24 => {
                assert!(epoch >= 3);
                assert_eq!(
                    body,
                    &[0],
                    "the client answers our KeyUpdate without asking back"
                );
                let current = self.read.iter().find(|e| e.epoch == epoch).unwrap();
                let secret = key_schedule::next_traffic_secret::<CipherSuite>(&current.secret)?;
                self.read.push(Epoch::new(epoch + 1, &secret)?);
                Ok(())
            }
            other => panic!("unexpected handshake message {other}"),
        }
    }

    fn on_client_hello(&mut self, message: &[u8], body: &[u8]) -> Result<(), TlsError> {
        let hello = parse_client_hello(body);
        assert_eq!(hello.legacy_version, DTLS12);
        assert!(hello.session_id.is_empty());
        assert!(hello.legacy_cookie.is_empty());
        assert!(hello.cipher_suites.contains(&CipherSuite::CODE_POINT));
        assert_eq!(hello.supported_versions, vec![DTLS13]);
        assert!(
            !hello.has_psk_modes,
            "no psk_key_exchange_modes without a PSK"
        );

        if self.options.retry && !self.retried {
            assert!(hello.cookie.is_none());
            self.retried = true;
            // The transcript starts over with the hash of the first ClientHello.
            let ch1 = CipherSuite::Hash::digest(message);
            self.transcript = CipherSuite::Hash::new();
            self.transcript
                .update(&[254, 0, 0, ch1.as_ref().len() as u8]);
            self.transcript.update(ch1.as_ref());

            let mut hrr = StdVec::new();
            hrr.extend_from_slice(&DTLS12.to_be_bytes());
            hrr.extend_from_slice(&HRR_RANDOM);
            hrr.push(0);
            hrr.extend_from_slice(&CipherSuite::CODE_POINT.to_be_bytes());
            hrr.push(0);
            let mut extensions = StdVec::new();
            push_extension(&mut extensions, 43, &DTLS13.to_be_bytes());
            let mut cookie = StdVec::new();
            push_vec16(&mut cookie, COOKIE);
            push_extension(&mut extensions, 44, &cookie);
            push_vec16(&mut hrr, &extensions);
            self.flight.clear();
            self.push_message(2, &hrr, 0, true);
            self.send_flight();
            return Ok(());
        }
        if self.options.retry {
            assert_eq!(
                hello.cookie.as_deref(),
                Some(COOKIE),
                "the cookie must be echoed"
            );
        }

        self.transcript.update(message);
        let client_share = hello
            .key_shares
            .iter()
            .find(|(group, _)| *group == SECP256R1)
            .map(|(_, key)| key.clone())
            .expect("a P-256 key share");
        let client_key = PublicKey::from_sec1(client_share.as_slice().try_into().unwrap()).unwrap();
        let secret = SecretKey::generate().unwrap();
        let shared = secret.diffie_hellman(&client_key).unwrap();
        let public = secret.public_key().unwrap().to_sec1();

        // ServerHello.
        let mut random = [0u8; 32];
        embassy_crypto::rng_fill_bytes(&mut random);
        let mut hello = StdVec::new();
        hello.extend_from_slice(&DTLS12.to_be_bytes());
        hello.extend_from_slice(&random);
        hello.push(0);
        hello.extend_from_slice(&CipherSuite::CODE_POINT.to_be_bytes());
        hello.push(0);
        let mut extensions = StdVec::new();
        push_extension(&mut extensions, 43, &DTLS13.to_be_bytes());
        let mut share = StdVec::new();
        share.extend_from_slice(&SECP256R1.to_be_bytes());
        push_vec16(&mut share, public.as_ref());
        push_extension(&mut extensions, 51, &share);
        push_vec16(&mut hello, &extensions);

        self.flight.clear();
        self.push_message(2, &hello, 0, true);
        self.schedule
            .handshake(shared.as_bytes(), &self.transcript)?;
        self.write_handshake = Some(Epoch::new(2, &self.schedule.server_handshake)?);
        self.read
            .push(Epoch::new(2, &self.schedule.client_handshake)?);

        // EncryptedExtensions: none.
        self.push_message(8, &[0, 0], 2, true);

        // Certificate: empty context, one entry with no extensions.
        let mut certificate = vec![0];
        let mut list = StdVec::new();
        push_vec24(&mut list, &self.certificate);
        list.extend_from_slice(&[0, 0]);
        push_vec24(&mut certificate, &list);
        self.push_message(11, &certificate, 2, true);

        // CertificateVerify.
        let signed = certificate_verify_message(
            b"TLS 1.3, server CertificateVerify\x00",
            self.transcript.clone().finalize().as_ref(),
        )?;
        let mut signature: heapless::Vec<u8, 512> = heapless::Vec::new();
        let key = PrivateKey::from_sec1_der(&self.key)?;
        key.sign(&signed, &mut signature)?;
        let mut verify = StdVec::new();
        verify.extend_from_slice(&ECDSA_SECP256R1_SHA256.to_be_bytes());
        push_vec16(&mut verify, &signature);
        self.push_message(15, &verify, 2, true);

        // Finished.
        let finished = key_schedule::finished_verify_data::<CipherSuite>(
            &self.schedule.server_handshake,
            &self.transcript,
        )?;
        self.push_message(20, finished.as_ref(), 2, true);
        self.schedule.application(&self.transcript)?;
        self.write_application = Some(Epoch::new(3, &self.schedule.server_application)?);

        self.send_flight();
        Ok(())
    }

    /// Add a message to our flight, and to the transcript when `transcript` is set.
    fn push_message(&mut self, msg_type: u8, body: &[u8], epoch: u64, transcript: bool) {
        if transcript {
            let mut tls = vec![msg_type];
            tls.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
            tls.extend_from_slice(body);
            self.transcript.update(&tls);
        }
        let mut bytes = vec![0; HANDSHAKE_HEADER_LEN];
        handshake::write_fragment_header(
            &mut bytes,
            msg_type,
            body.len(),
            self.next_msg_seq,
            0,
            body.len(),
        );
        bytes.extend_from_slice(body);
        self.next_msg_seq += 1;
        self.flight.push(OutMessage { epoch, bytes });
    }

    /// Send our flight, fragmenting each message to the MTU and packing records into
    /// datagrams. A retransmission uses new record numbers.
    fn send_flight(&mut self) {
        let mtu = self.options.mtu;
        let mut datagram = StdVec::new();
        let mut sent = StdVec::new();
        for i in 0..self.flight.len() {
            let epoch = self.flight[i].epoch;
            let message = self.flight[i].bytes.clone();
            let overhead = if epoch == 0 { 13 } else { 22 };
            let length = message.len() - HANDSHAKE_HEADER_LEN;
            let msg_seq = u16::from_be_bytes([message[4], message[5]]);
            let mut offset = 0;
            loop {
                let room = mtu.saturating_sub(datagram.len() + overhead + HANDSHAKE_HEADER_LEN);
                if room < 32 && !datagram.is_empty() {
                    self.flush(&mut datagram);
                    continue;
                }
                let take = room.min(length - offset);
                let mut content = vec![0; HANDSHAKE_HEADER_LEN];
                handshake::write_fragment_header(
                    &mut content,
                    message[0],
                    length,
                    msg_seq,
                    offset,
                    take,
                );
                content.extend_from_slice(
                    &message[HANDSHAKE_HEADER_LEN + offset..HANDSHAKE_HEADER_LEN + offset + take],
                );
                let (record, number) = self.protect(epoch, ContentType::Handshake, &content);
                sent.push(number);
                datagram.extend_from_slice(&record);
                offset += take;
                if offset >= length {
                    break;
                }
            }
        }
        self.flush(&mut datagram);
        if self.connected {
            self.pending_records = sent;
        }
    }

    fn flush(&mut self, datagram: &mut StdVec<u8>) {
        if !datagram.is_empty() {
            self.socket.deliver(datagram);
            datagram.clear();
        }
    }

    /// Protect one record. Returns its bytes and its record number.
    fn protect(
        &mut self,
        epoch: u64,
        content_type: ContentType,
        content: &[u8],
    ) -> (StdVec<u8>, RecordNumber) {
        if epoch == 0 {
            let mut out = vec![0; 13];
            let seq = self.plaintext_seq;
            self.plaintext_seq += 1;
            record::write_plaintext_header(&mut out, content_type, seq, content.len()).unwrap();
            out.extend_from_slice(content);
            return (out, RecordNumber { epoch: 0, seq });
        }
        let keys = if epoch == 2 {
            self.write_handshake.as_mut().unwrap()
        } else {
            self.write_application.as_mut().unwrap()
        };
        let mut out = vec![0; content.len() + 64];
        let (len, seq) = keys.seal_copy(content_type, content, &mut out).unwrap();
        out.truncate(len);
        (
            out,
            RecordNumber {
                epoch: keys.epoch,
                seq,
            },
        )
    }

    fn send_record(&mut self, content_type: ContentType, content: &[u8]) {
        let epoch = self.write_application.as_ref().unwrap().epoch;
        let (bytes, _) = self.protect(epoch, content_type, content);
        self.socket.deliver(&bytes);
    }

    fn send_ack(&mut self, records: &[RecordNumber]) {
        let mut content = vec![0; 2 + 16 * records.len()];
        handshake::encode_ack(records, &mut content).unwrap();
        self.send_record(ContentType::Ack, &content);
    }

    fn start_post_handshake(&mut self, kind: Pending) {
        self.flight.clear();
        let epoch = self.write_application.as_ref().unwrap().epoch;
        match kind {
            Pending::Ticket => {
                // lifetime, age_add, nonce, ticket, no extensions.
                let mut ticket = StdVec::new();
                ticket.extend_from_slice(&3600u32.to_be_bytes());
                ticket.extend_from_slice(&7u32.to_be_bytes());
                ticket.extend_from_slice(&[1, 0]);
                push_vec16(&mut ticket, b"an opaque ticket");
                ticket.extend_from_slice(&[0, 0]);
                self.push_message(4, &ticket, epoch, false);
            }
            Pending::KeyUpdate => self.push_message(24, &[1], epoch, false),
        }
        self.pending = Some(kind);
        self.send_flight();
    }
}

fn push_vec16(out: &mut StdVec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    out.extend_from_slice(data);
}

fn push_vec24(out: &mut StdVec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(data);
}

fn push_extension(out: &mut StdVec<u8>, kind: u16, data: &[u8]) {
    out.extend_from_slice(&kind.to_be_bytes());
    push_vec16(out, data);
}

struct ParsedClientHello {
    legacy_version: u16,
    session_id: StdVec<u8>,
    legacy_cookie: StdVec<u8>,
    cipher_suites: StdVec<u16>,
    supported_versions: StdVec<u16>,
    key_shares: StdVec<(u16, StdVec<u8>)>,
    cookie: Option<StdVec<u8>>,
    has_psk_modes: bool,
}

/// A byte reader that panics on malformed input: the client under test must not send any.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        let b = self.take(2);
        u16::from_be_bytes([b[0], b[1]])
    }
    fn vec8(&mut self) -> &'a [u8] {
        let n = usize::from(self.u8());
        self.take(n)
    }
    fn vec16(&mut self) -> &'a [u8] {
        let n = usize::from(self.u16());
        self.take(n)
    }
}

fn parse_client_hello(body: &[u8]) -> ParsedClientHello {
    let mut r = Reader(body);
    let legacy_version = r.u16();
    r.take(32);
    let session_id = r.vec8().to_vec();
    let legacy_cookie = r.vec8().to_vec();
    let mut suites = Reader(r.vec16());
    let mut cipher_suites = StdVec::new();
    while !suites.0.is_empty() {
        cipher_suites.push(suites.u16());
    }
    assert_eq!(r.vec8(), &[0], "only the null compression method");
    let mut extensions = Reader(r.vec16());
    assert!(r.0.is_empty(), "nothing after the extensions");

    let mut hello = ParsedClientHello {
        legacy_version,
        session_id,
        legacy_cookie,
        cipher_suites,
        supported_versions: StdVec::new(),
        key_shares: StdVec::new(),
        cookie: None,
        has_psk_modes: false,
    };
    let mut seen = StdVec::new();
    while !extensions.0.is_empty() {
        let kind = extensions.u16();
        assert!(!seen.contains(&kind), "extension {kind} twice");
        seen.push(kind);
        let mut data = Reader(extensions.vec16());
        match kind {
            43 => {
                let mut versions = Reader(data.vec8());
                while !versions.0.is_empty() {
                    hello.supported_versions.push(versions.u16());
                }
            }
            44 => hello.cookie = Some(data.vec16().to_vec()),
            45 => hello.has_psk_modes = true,
            51 => {
                let mut shares = Reader(data.vec16());
                while !shares.0.is_empty() {
                    let group = shares.u16();
                    hello.key_shares.push((group, shares.vec16().to_vec()));
                }
            }
            _ => {}
        }
    }
    hello
}

// ---------------------------------------------------------------------------------------------
// Tests

/// Start a server on `server_end`; returns its report when the connection ends.
fn spawn_server(options: ServerOptions, server_end: End) -> tokio::task::JoinHandle<ServerReport> {
    tokio::spawn(Server::<Aes128GcmSha256>::new(options, server_end).run())
}

pub(super) struct Buffers {
    pub(super) rx: StdVec<u8>,
    pub(super) tx: StdVec<u8>,
    pub(super) handshake: StdVec<u8>,
}

impl Buffers {
    pub(super) fn new() -> Self {
        Self {
            rx: vec![0; 2048],
            tx: vec![0; 2048],
            handshake: vec![0; 2048],
        }
    }
}

/// The receive timeout of our client and server in these tests: one tick of the resend wait.
const TICK: Duration = Duration::from_millis(30);

/// Resend after 30 ms, waiting at most 16 ticks (480 ms) between resends.
pub(super) fn fast() -> DtlsConfig {
    DtlsConfig::new().with_max_backoff(16)
}

type Client<'a> = DtlsConnection<'a, End, Aes128GcmSha256>;

fn client<'a>(end: End, config: DtlsConfig, b: &'a mut Buffers) -> Client<'a> {
    client_with_tick(end, config, b, TICK)
}

fn client_with_tick<'a>(
    end: End,
    config: DtlsConfig,
    b: &'a mut Buffers,
    tick: Duration,
) -> Client<'a> {
    DtlsConnection::new(
        end.with_timeout(tick),
        config,
        &mut b.rx,
        &mut b.tx,
        &mut b.handshake,
    )
}

async fn open(client: &mut Client<'_>) {
    let config = TlsConfig::new().with_server_name("factbird.com");
    client
        .open(TlsContext::new(&config, InsecureNoVerify))
        .await
        .expect("handshake");
}

async fn echo(client: &mut Client<'_>, message: &[u8]) {
    client.send(message).await.expect("send");
    let mut buf = [0u8; 256];
    let len = recv_retrying(client, &mut buf).await.expect("recv");
    assert_eq!(&buf[..len], message);
}

/// Receive, calling again after a socket timeout, as an application does.
async fn recv_retrying(
    connection: &mut DtlsConnection<'_, End, Aes128GcmSha256>,
    buf: &mut [u8],
) -> Result<usize, TlsError> {
    loop {
        match connection.recv(buf).await {
            Err(TlsError::Io(embedded_io::ErrorKind::TimedOut)) => continue,
            result => return result,
        }
    }
}

/// Each test gets a deadline, so that a hang fails instead of stalling the suite.
async fn within<T>(future: impl core::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .expect("the test took too long")
}

#[tokio::test]
async fn handshake_echo_and_close() {
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_server(ServerOptions::default(), server_end);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open(&mut client).await;
        assert!(client.is_open());
        echo(&mut client, b"ping").await;
        echo(&mut client, b"pong").await;
        client.close().await.expect("close");

        let report = server.await.unwrap();
        assert!(report.handshake_done);
        assert!(report.close_notify);
        assert_eq!(report.echoed, vec![b"ping".to_vec(), b"pong".to_vec()]);
        assert_eq!(report.client_epochs, vec![2, 3]);
        assert_eq!(report.flight_retransmissions, 0);
        // ClientHello; Finished; two messages; close_notify.
        assert_eq!(link.lock().unwrap().log.to_server.len(), 5);
    })
    .await;
}

#[tokio::test]
async fn hello_retry_request_with_a_cookie() {
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_server(
            ServerOptions {
                retry: true,
                ..Default::default()
            },
            server_end,
        );
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open(&mut client).await;
        echo(&mut client, b"after retry").await;
        client.close().await.unwrap();
        assert!(server.await.unwrap().handshake_done);
        // Two ClientHellos; Finished; the message; close_notify.
        assert_eq!(link.lock().unwrap().log.to_server.len(), 5);
    })
    .await;
}

#[tokio::test]
async fn small_mtu_fragments_the_certificate() {
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_server(
            ServerOptions {
                mtu: 256,
                ..Default::default()
            },
            server_end,
        );
        let mut b = Buffers::new();
        let mut client = client(client_end, fast().with_mtu(256), &mut b);
        open(&mut client).await;
        echo(&mut client, b"small").await;
        client.close().await.unwrap();
        server.await.unwrap();

        let link = link.lock().unwrap();
        assert!(
            link.log.to_client.len() >= 3,
            "the server flight spans datagrams"
        );
        for datagram in link.log.to_client.iter().chain(&link.log.to_server) {
            assert!(
                datagram.len() <= 256,
                "a datagram of {} bytes",
                datagram.len()
            );
        }
    })
    .await;
}

/// Drop one datagram in each phase of the handshake; the client must recover each time.
#[tokio::test]
async fn lost_datagrams_are_retransmitted() {
    within(async {
        // The first ClientHello, the server's first flight, the client Finished, and the
        // server's ACK of it.
        for (drop_direction, drop_index) in [
            (Direction::ToServer, 0),
            (Direction::ToClient, 0),
            (Direction::ToServer, 1),
            (Direction::ToClient, 1),
        ] {
            let (client_end, server_end, link) = link(move |direction, index, _| {
                if direction == drop_direction && index == drop_index {
                    Action::Drop
                } else {
                    Action::Pass
                }
            });
            let server = spawn_server(ServerOptions::default(), server_end);
            let mut b = Buffers::new();
            let mut client = client(client_end, fast(), &mut b);
            let config = TlsConfig::new().with_server_name("factbird.com");
            client
                .open(TlsContext::new(&config, InsecureNoVerify))
                .await
                .unwrap_or_else(|e| panic!("dropping {drop_direction:?} #{drop_index}: {e:?}"));
            echo(&mut client, b"recovered").await;
            client.close().await.unwrap();
            assert!(server.await.unwrap().handshake_done);
            assert_eq!(link.lock().unwrap().log.dropped, 1);
        }
    })
    .await;
}

/// Lose a third of the datagrams in each direction, deterministically.
#[tokio::test]
async fn a_lossy_link() {
    within(async {
        let (client_end, server_end, _link) = link(|_, index, _| {
            if index % 3 == 1 {
                Action::Drop
            } else {
                Action::Pass
            }
        });
        let server = spawn_server(
            ServerOptions {
                mtu: 300,
                ..Default::default()
            },
            server_end,
        );
        let mut b = Buffers::new();
        let mut client = client(
            client_end,
            fast().with_mtu(300).with_max_retransmissions(10),
            &mut b,
        );
        open(&mut client).await;
        server.abort();
    })
    .await;
}

#[tokio::test]
async fn new_session_ticket_is_acknowledged() {
    within(async {
        let (client_end, server_end, _link) = clean_link();
        let server = spawn_server(
            ServerOptions {
                ticket: true,
                ..Default::default()
            },
            server_end,
        );
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open(&mut client).await;
        // The ticket arrives before the echo; recv handles it on the way.
        echo(&mut client, b"one").await;
        echo(&mut client, b"two").await;
        client.close().await.unwrap();
        let report = server.await.unwrap();
        assert!(
            report.ticket_acked,
            "the client must ACK the NewSessionTicket"
        );
    })
    .await;
}

#[tokio::test]
async fn key_update_requested_by_the_server() {
    within(async {
        let (client_end, server_end, _link) = clean_link();
        let server = spawn_server(
            ServerOptions {
                key_update_after: Some(1),
                ..Default::default()
            },
            server_end,
        );
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open(&mut client).await;
        for i in 0..5 {
            echo(&mut client, format!("message {i}").as_bytes()).await;
        }
        client.close().await.unwrap();
        let report = server.await.unwrap();
        assert!(report.key_update_acked, "the client must ACK the KeyUpdate");
        assert!(
            report.client_epochs.contains(&4),
            "the client must move to epoch 4, saw {:?}",
            report.client_epochs
        );
        assert_eq!(report.echoed.len(), 5);
    })
    .await;
}

#[tokio::test]
async fn tampered_and_replayed_records_are_dropped() {
    within(async {
        // After the handshake, each server datagram comes once tampered with, then twice
        // intact. The client must deliver each echo exactly once.
        let (client_end, server_end, _link) = link(|direction, index, _| {
            if direction == Direction::ToClient && index >= 2 {
                if index % 2 == 0 {
                    Action::Tamper
                } else {
                    Action::Duplicate
                }
            } else {
                Action::Pass
            }
        });
        let server = spawn_server(ServerOptions::default(), server_end);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open(&mut client).await;
        for i in 0..4 {
            echo(&mut client, format!("message {i}").as_bytes()).await;
        }
        client.close().await.unwrap();
        let report = server.await.unwrap();
        assert_eq!(report.echoed.len(), 4);
    })
    .await;
}

#[tokio::test]
async fn an_unanswered_client_hello_times_out() {
    within(async {
        let (client_end, _server_end, link) = link(|_, _, _| Action::Drop);
        let mut b = Buffers::new();
        let mut client = client_with_tick(
            client_end,
            DtlsConfig::new()
                .with_max_backoff(4)
                .with_max_retransmissions(3),
            &mut b,
            Duration::from_millis(5),
        );
        let config = TlsConfig::new().with_server_name("factbird.com");
        let result = client
            .open(TlsContext::new(&config, InsecureNoVerify))
            .await;
        assert!(matches!(result, Err(TlsError::Timeout)), "{result:?}");
        // The first ClientHello and three retransmissions.
        assert_eq!(link.lock().unwrap().log.to_server.len(), 4);
    })
    .await;
}

// ---------------------------------------------------------------------------------------------
// Our client against our server

const PEER: &[u8] = b"192.0.2.7:5684";
const COOKIE_SECRET: [u8; 32] = [7; 32];

/// Run our server on `end`, echoing every message until the client closes. Returns how many
/// messages it echoed, or the handshake error.
async fn run_our_server(
    end: End,
    config: DtlsConfig,
    without_cookie: bool,
    peer: &'static [u8],
) -> Result<usize, TlsError> {
    let cert = pem_parser::pem_to_der(include_str!("../../tests/data/server-cert.pem"));
    let key_der = pem_parser::pem_to_der(include_str!("../../tests/data/server-key.pem"));
    let key = PrivateKey::from_sec1_der(&key_der).unwrap();
    let certificates = [Certificate::X509(&cert[..])];
    let mut b = Buffers::new();
    let mut server: DtlsConnection<'_, _, Aes128GcmSha256> = DtlsConnection::new(
        end.with_timeout(TICK),
        config,
        &mut b.rx,
        &mut b.tx,
        &mut b.handshake,
    );
    let mut context = DtlsServerContext::new(&certificates, &key, &COOKIE_SECRET, peer);
    if without_cookie {
        context = context.without_cookie();
    }
    // No ClientHello before the socket's timeout: wait again, as a real server would.
    loop {
        match server.accept(context.clone()).await {
            Err(TlsError::Io(embedded_io::ErrorKind::TimedOut)) => continue,
            result => break result?,
        }
    }
    let mut echoed = 0;
    let mut buf = [0u8; 512];
    loop {
        match recv_retrying(&mut server, &mut buf).await {
            Ok(len) => {
                server.send(&buf[..len]).await?;
                echoed += 1;
            }
            Err(TlsError::ConnectionClosed) => return Ok(echoed),
            Err(e) => return Err(e),
        }
    }
}

/// Spawn our server on a thread of its own: `PrivateKey` is not `Send`, so the server future
/// is not either.
fn spawn_our_server(
    end: End,
    config: DtlsConfig,
    without_cookie: bool,
    peer: &'static [u8],
) -> std::thread::JoinHandle<Result<usize, TlsError>> {
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(run_our_server(end, config, without_cookie, peer))
    })
}

/// The client checks the server's certificate chain and signature for real here.
#[cfg(feature = "rustpki")]
async fn open_verified(client: &mut Client<'_>) -> Result<(), TlsError> {
    let ca = pem_parser::pem_to_der(include_str!("../../tests/data/ca-cert.pem"));
    // The test certificate is for "localhost".
    let config = TlsConfig::new().with_server_name("localhost");
    let verifier: crate::pki::CertVerifier<
        '_,
        Aes128GcmSha256,
        crate::config::InsecureIgnoreDates,
        4096,
    > = crate::pki::CertVerifier::new(Certificate::X509(&ca[..]));
    client.open(TlsContext::new(&config, verifier)).await
}

#[cfg(not(feature = "rustpki"))]
async fn open_verified(client: &mut Client<'_>) -> Result<(), TlsError> {
    let config = TlsConfig::new().with_server_name("factbird.com");
    client
        .open(TlsContext::new(&config, InsecureNoVerify))
        .await
}

#[tokio::test]
async fn our_client_and_our_server_with_a_cookie() {
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_our_server(server_end, fast(), false, PEER);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open_verified(&mut client).await.expect("handshake");
        for i in 0..3 {
            echo(&mut client, format!("hello {i}").as_bytes()).await;
        }
        client.close().await.unwrap();
        assert_eq!(server.join().unwrap().expect("server"), 3);
        // Two ClientHellos, the Finished, three messages and close_notify.
        assert_eq!(link.lock().unwrap().log.to_server.len(), 7);
    })
    .await;
}

#[tokio::test]
async fn our_client_and_our_server_without_a_cookie() {
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_our_server(server_end, fast(), true, PEER);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        if let Err(e) = open_verified(&mut client).await {
            drop(client);
            panic!("handshake: {e:?}; server: {:?}", server.join().unwrap());
        }
        echo(&mut client, b"no cookie").await;
        client.close().await.unwrap();
        assert_eq!(server.join().unwrap().expect("server"), 1);
        assert_eq!(link.lock().unwrap().log.to_server.len(), 4);
    })
    .await;
}

#[tokio::test]
async fn our_server_fragments_to_a_small_mtu() {
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_our_server(server_end, fast().with_mtu(256), false, PEER);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast().with_mtu(256), &mut b);
        open_verified(&mut client).await.expect("handshake");
        echo(&mut client, b"small").await;
        client.close().await.unwrap();
        server.join().unwrap().expect("server");
        let link = link.lock().unwrap();
        assert!(link.log.to_client.len() >= 4);
        for datagram in link.log.to_client.iter().chain(&link.log.to_server) {
            assert!(
                datagram.len() <= 256,
                "a datagram of {} bytes",
                datagram.len()
            );
        }
    })
    .await;
}

/// Drop each handshake datagram in turn: the two ClientHellos and the Finished one way; the
/// HelloRetryRequest, the server's flight and its ACK the other. (Application data is not
/// retransmitted, so its loss is the application's to handle.)
#[tokio::test]
async fn our_client_and_server_recover_from_loss() {
    within(async {
        for direction in [Direction::ToServer, Direction::ToClient] {
            for drop_index in 0..3 {
                let (client_end, server_end, _link) = link(move |d, index, _| {
                    if d == direction && index == drop_index {
                        Action::Drop
                    } else {
                        Action::Pass
                    }
                });
                let server = spawn_our_server(server_end, fast(), false, PEER);
                let mut b = Buffers::new();
                let mut client = client(client_end, fast(), &mut b);
                open_verified(&mut client)
                    .await
                    .unwrap_or_else(|e| panic!("dropping {direction:?} #{drop_index}: {e:?}"));
                echo(&mut client, b"recovered").await;
                client.close().await.unwrap();
                // close_notify itself may be the lost datagram; the server then ends with the
                // link.
                let _ = server.join().unwrap();
            }
        }
    })
    .await;
}

#[tokio::test]
async fn our_client_and_server_on_a_lossy_link() {
    within(async {
        let (client_end, server_end, _link) = link(|_, index, _| {
            if index % 4 == 2 {
                Action::Drop
            } else {
                Action::Pass
            }
        });
        let server = spawn_our_server(
            server_end,
            fast().with_mtu(300).with_max_retransmissions(10),
            false,
            PEER,
        );
        let mut b = Buffers::new();
        let mut client = client(
            client_end,
            fast().with_mtu(300).with_max_retransmissions(10),
            &mut b,
        );
        open_verified(&mut client).await.expect("handshake");
        drop(client);
        let _ = server.join();
    })
    .await;
}

/// A cookie is bound to the address it was issued to: replaying the second ClientHello from
/// another address gets it dropped.
#[tokio::test]
async fn a_cookie_from_another_address_is_refused() {
    within(async {
        // Capture a ClientHello carrying a cookie for PEER.
        let (client_end, server_end, link) = clean_link();
        let server = spawn_our_server(server_end, fast(), false, PEER);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open_verified(&mut client).await.expect("handshake");
        client.close().await.unwrap();
        server.join().unwrap().unwrap();
        let second_hello = link.lock().unwrap().log.to_server[1].clone();

        // Present it to a server that sees the client at another address.
        let (mut attacker, server_end, link) = clean_link();
        let server = spawn_our_server(server_end, fast(), false, b"198.51.100.1:5684");
        attacker.send(&second_hello).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            link.lock().unwrap().log.to_client.is_empty(),
            "the server must not answer a cookie made for another address"
        );
        drop(attacker);
        assert!(server.join().unwrap().is_err());
    })
    .await;
}

#[tokio::test]
async fn our_server_with_the_hand_written_checks() {
    // The hand-written server's ClientHello checks, applied to what our client sends our
    // server: legacy fields and versions.
    within(async {
        let (client_end, server_end, link) = clean_link();
        let server = spawn_our_server(server_end, fast(), false, PEER);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        open_verified(&mut client).await.expect("handshake");
        client.close().await.unwrap();
        server.join().unwrap().unwrap();
        let link = link.lock().unwrap();
        // The HelloRetryRequest takes the first ClientHello's record number, 0.
        let hrr = &link.log.to_client[0];
        assert_eq!(hrr[0], 22);
        assert_eq!(&hrr[3..11], &[0, 0, 0, 0, 0, 0, 0, 0]);
        let hello = &link.log.to_server[1];
        let body = &hello[13 + 12..];
        let parsed = parse_client_hello(body);
        assert_eq!(parsed.supported_versions, vec![DTLS13]);
        assert!(parsed.cookie.is_some());
    })
    .await;
}

/// With a real verifier, the wrong server name fails the handshake: the client does check the
/// server's certificate and signature.
#[cfg(feature = "rustpki")]
#[tokio::test]
async fn a_certificate_for_another_name_is_refused() {
    within(async {
        let (client_end, server_end, _link) = clean_link();
        let server = spawn_our_server(server_end, fast(), true, PEER);
        let mut b = Buffers::new();
        let mut client = client(client_end, fast(), &mut b);
        let ca = pem_parser::pem_to_der(include_str!("../../tests/data/ca-cert.pem"));
        let config = TlsConfig::new().with_server_name("example.com");
        let verifier: crate::pki::CertVerifier<
            '_,
            Aes128GcmSha256,
            crate::config::InsecureIgnoreDates,
            4096,
        > = crate::pki::CertVerifier::new(Certificate::X509(&ca[..]));
        let result = client.open(TlsContext::new(&config, verifier)).await;
        assert!(
            matches!(result, Err(TlsError::InvalidCertificate)),
            "{result:?}"
        );
        drop(client);
        assert!(server.join().unwrap().is_err());
    })
    .await;
}
