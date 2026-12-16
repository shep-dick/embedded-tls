//! A DTLS 1.3 client and server (RFC 9147) over datagram transports.
//!
//! DTLS 1.3 is TLS 1.3 adapted to transports that lose, reorder and duplicate datagrams, such
//! as UDP. This module reuses the TLS 1.3 handshake messages, certificate verification and
//! cryptography of this crate, and adds what DTLS needs on top:
//!
//! - the DTLS record layer, with epochs, the unified `DTLSCiphertext` header and encrypted
//!   record sequence numbers (RFC 9147, Section 4);
//! - handshake message sequence numbers, fragmentation and reassembly (Section 5);
//! - retransmission of lost flights with exponential back-off, and `ACK` records (Sections 5.8
//!   and 7);
//! - the `HelloRetryRequest` cookie exchange servers use to avoid amplification (Section 5.1);
//! - a 64-record anti-replay window (Section 4.5.1);
//! - `NewSessionTicket` and `KeyUpdate` after the handshake (Section 8).
//!
//! Like the rest of the crate, it is `no_std`, does not allocate and works with Embassy: the
//! socket is any [`DatagramSocket`].
//!
//! # Timeouts
//!
//! Like the rest of the crate, DTLS has no timer of its own. A lost flight is resent when the
//! socket's `recv` returns an error of kind [`embedded_io::ErrorKind::TimedOut`], so **give the
//! socket a receive timeout**: RFC 9147 recommends one second. Each timeout counts as one tick.
//! The first resend comes after one tick, and the wait doubles after each resend, up to
//! [`DtlsConfig::with_max_backoff`] ticks. Without a timeout on the socket, a lost datagram
//! stalls the handshake.
//!
//! With Embassy, wrap the socket's receive in `embassy_time::with_timeout` and turn its
//! `TimeoutError` into an error of kind `TimedOut`; with Tokio, use `tokio::time::timeout`.
//!
//! # Example
//!
//! ```no_run
//! # async fn example(socket: impl embedded_tls::dtls::DatagramSocket) {
//! use embedded_tls::dtls::{DtlsConfig, DtlsConnection};
//! use embedded_tls::{Aes128GcmSha256, InsecureNoVerify, TlsConfig, TlsContext};
//!
//! let mut rx = [0; 2048];
//! let mut tx = [0; 2048];
//! let mut handshake = [0; 4096];
//! // `socket` returns a `TimedOut` error after a second without a datagram.
//! let mut dtls: DtlsConnection<_, Aes128GcmSha256> = DtlsConnection::new(
//!     socket,
//!     DtlsConfig::new(),
//!     &mut rx,
//!     &mut tx,
//!     &mut handshake,
//! );
//! let config = TlsConfig::new().with_server_name("example.com");
//! dtls.open(TlsContext::new(&config, InsecureNoVerify)).await.unwrap();
//! dtls.send(b"ping").await.unwrap();
//! let mut buf = [0; 1024];
//! let len = dtls.recv(&mut buf).await.unwrap();
//! # }
//! ```
//!
//! # Server
//!
//! [`DtlsConnection::accept`] runs the same connection as a server. It authenticates with a
//! certificate chain and private key, and by default answers each client's first `ClientHello`
//! with a stateless cookie (see [`DtlsServerContext`]). After `accept` returns, `send`, `recv`
//! and `close` work as on the client. One connection serves one client: route datagrams by
//! the sender's address to the connection for that peer.
//!
//! # Interoperability
//!
//! `tests/dtls_interop.rs` runs the client and the server against wolfSSL 5.8.2's example
//! server and client: with and without cookies, with a `KeyUpdate` from the server, and with
//! a client that sends no key share. Set `WOLFSSL_DIR` to a wolfSSL tree built with
//! `--enable-dtls --enable-dtls13` to run them.
//!
//! # Limits
//!
//! - The server does not ask for client certificates, and its key exchange group is the one
//!   chosen at build time (`x25519`, `key-share-p384` or P-256 otherwise).
//! - No pre-shared keys, session resumption or early data. A `NewSessionTicket` is acknowledged
//!   and otherwise ignored, and the server sends none.
//! - No connection IDs (RFC 9146).
//! - On the client, a `HelloRetryRequest` that asks for another key share is refused; one that
//!   carries only a cookie is answered.
//! - Application data records are not fragmented: each [`DtlsConnection::send`] is one record in
//!   one datagram, and must fit the configured MTU.

mod handshake;
mod key_schedule;
mod record;
mod server;

pub use server::DtlsServerContext;

pub use record::SnCipher;

use embedded_io::{Error as _, ErrorKind};
use heapless::Vec;

use crate::alert::{AlertDescription, AlertLevel};
use crate::buffer::CryptoBuffer;
use crate::config::{
    Aes128GcmSha256, Aes256GcmSha384, Certificate, PrivateKey, TlsCipherSuite, TlsContext,
    TlsVerifier,
};
use crate::crypto::{TlsHash, certificate_verify_message};
use crate::handshake::certificate::CertificateRef;
use crate::handshake::certificate_request::CertificateRequest;
use crate::handshake::client_hello::ClientHello;
use crate::handshake::finished::Finished;
use crate::handshake::{ClientHandshake, ServerHandshake};
use crate::parse_buffer::ParseBuffer;
use crate::{CertificateVerify, TlsError};

use handshake::{
    FragmentOutcome, HANDSHAKE_HEADER_LEN, HANDSHAKE_KEY_UPDATE, HANDSHAKE_MESSAGE_HASH,
    HANDSHAKE_NEW_SESSION_TICKET, HANDSHAKE_SERVER_HELLO, MAX_COOKIE_LEN, Reassembler,
    RecordNumber, ServerHelloKind, TLS_HANDSHAKE_HEADER_LEN,
};
use key_schedule::KeySchedule;
use record::{
    CIPHERTEXT_HEADER_LEN, CIPHERTEXT_OVERHEAD, ContentType, Epoch, PLAINTEXT_HEADER_LEN, RawRecord,
};

/// A TLS 1.3 cipher suite that DTLS 1.3 can use: it also names the cipher that protects record
/// sequence numbers (RFC 9147, Section 4.2.3).
pub trait DtlsCipherSuite: TlsCipherSuite {
    /// The block cipher keyed with `sn_key`.
    type SnCipher: SnCipher;
}

impl DtlsCipherSuite for Aes128GcmSha256 {
    type SnCipher = embassy_crypto::Aes128;
}

impl DtlsCipherSuite for Aes256GcmSha384 {
    type SnCipher = embassy_crypto::Aes256;
}

/// A connected datagram socket, such as a UDP socket with a fixed peer.
///
/// Each `send` is one datagram, and each `recv` returns one whole datagram. `recv` should
/// return an error of kind [`embedded_io::ErrorKind::TimedOut`] when no datagram arrives within
/// the socket's receive timeout: that is what drives retransmission (see the module
/// documentation). A timeout must lose nothing: the next `recv` returns the next datagram.
#[allow(async_fn_in_trait)]
pub trait DatagramSocket {
    /// The socket's error.
    type Error: embedded_io::Error;

    /// Send one datagram.
    async fn send(&mut self, datagram: &[u8]) -> Result<(), Self::Error>;

    /// Receive one datagram into `buf`, and return its length.
    async fn recv(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error>;
}

impl<T: DatagramSocket> DatagramSocket for &mut T {
    type Error = T::Error;

    async fn send(&mut self, datagram: &[u8]) -> Result<(), Self::Error> {
        T::send(self, datagram).await
    }

    async fn recv(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        T::recv(self, buf).await
    }
}

/// Transport settings of a DTLS connection.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[must_use = "DtlsConfig does nothing unless consumed"]
pub struct DtlsConfig {
    mtu: usize,
    max_backoff: u8,
    max_retransmissions: u8,
}

impl Default for DtlsConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl DtlsConfig {
    /// The defaults: datagrams of at most 1200 bytes, a wait between resends that doubles up to
    /// 60 socket timeouts, and at most 6 retransmissions of a flight.
    pub const fn new() -> Self {
        Self {
            mtu: 1200,
            max_backoff: 60,
            max_retransmissions: 6,
        }
    }

    /// The largest datagram to send, in bytes. Handshake messages are fragmented to fit; each
    /// application data record must fit on its own. At least 256.
    pub const fn with_mtu(mut self, mtu: usize) -> Self {
        self.mtu = if mtu < 256 { 256 } else { mtu };
        self
    }

    /// The longest wait between resends of a flight, counted in socket receive timeouts. The
    /// first resend comes after one timeout, and the wait doubles at each resend up to this
    /// many. With a one-second socket timeout, the default of 60 matches RFC 9147. At least 1.
    pub const fn with_max_backoff(mut self, timeouts: u8) -> Self {
        self.max_backoff = if timeouts == 0 { 1 } else { timeouts };
        self
    }

    /// How many times a flight is retransmitted before the connection gives up with
    /// [`TlsError::Timeout`].
    pub const fn with_max_retransmissions(mut self, count: u8) -> Self {
        self.max_retransmissions = count;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
enum Phase {
    Idle,
    WaitServerHello,
    WaitServerFlight,
    WaitAck,
    /// Server: waiting for a `ClientHello`, keeping no state until it carries our cookie.
    WaitClientHello,
    /// Server: our flight is out, waiting for the client's `Finished`.
    WaitClientFlight,
    Connected,
    Closed,
}

/// The epoch a flight or record is protected under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Protection {
    /// Epoch 0, in the clear.
    Plaintext,
    /// Epoch 2, the handshake traffic keys.
    Handshake,
    /// Epoch 3 or later, the application traffic keys.
    Application,
}

impl Protection {
    fn content_offset(self) -> usize {
        match self {
            Protection::Plaintext => PLAINTEXT_HEADER_LEN,
            _ => CIPHERTEXT_HEADER_LEN,
        }
    }

    fn overhead(self) -> usize {
        match self {
            Protection::Plaintext => PLAINTEXT_HEADER_LEN,
            _ => CIPHERTEXT_OVERHEAD,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FlightMessage {
    /// Where the message is in the transmit buffer, in TLS 1.3 format.
    start: usize,
    len: usize,
    seq: u16,
    /// The epoch the message goes in: a server's flight starts in the clear and goes on in
    /// epoch 2.
    protection: Protection,
}

#[derive(Debug, Clone, Copy)]
struct SentRecord {
    number: RecordNumber,
    round: u8,
    /// Which message of the flight the record carries a fragment of.
    message: u8,
    acked: bool,
}

/// Our last flight, kept for retransmission until the peer acknowledges it.
struct Flight {
    /// The messages occupy the transmit buffer up to here; datagrams are built after it.
    end: usize,
    messages: Vec<FlightMessage, 6>,
    protection: Protection,
    records: Vec<SentRecord, 32>,
    round: u8,
    active: bool,
}

impl Flight {
    fn new() -> Self {
        Self {
            end: 0,
            messages: Vec::new(),
            protection: Protection::Plaintext,
            records: Vec::new(),
            round: 0,
            active: false,
        }
    }

    /// Note a record sent in the current round, carrying a fragment of message `message`.
    fn log(&mut self, number: RecordNumber, message: u8) {
        if self.records.is_full() {
            let round = self.round;
            self.records.retain(|r| r.round == round);
        }
        // A round too large to track cannot be acknowledged explicitly; the peer's next
        // flight still acknowledges it implicitly.
        let _ = self.records.push(SentRecord {
            number,
            round: self.round,
            message,
            acked: false,
        });
    }

    /// Whether the peer acknowledged every fragment of message `message` in some round: it
    /// then has the message, and a retransmission can leave it out (RFC 9147, Section 7.1).
    fn message_acked(&self, message: u8) -> bool {
        self.records.iter().any(|r| {
            r.message == message
                && r.acked
                && self
                    .records
                    .iter()
                    .filter(|o| o.round == r.round && o.message == message)
                    .all(|o| o.acked)
        })
    }

    /// Mark `number` as acknowledged, and return whether every record of one transmission of
    /// the flight is now acknowledged.
    fn ack(&mut self, number: RecordNumber) -> bool {
        for record in &mut self.records {
            if record.number == number {
                record.acked = true;
            }
        }
        self.records.iter().any(|r| {
            let round = r.round;
            self.records
                .iter()
                .filter(|o| o.round == round)
                .all(|o| o.acked)
        })
    }
}

/// How far the server has proven its identity (RFC 8446, Section 4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServerAuth {
    None,
    Certificate,
    Signed,
}

/// What processing a datagram led to.
#[derive(Debug, Default)]
struct Outcome {
    /// At least one record was new and authentic.
    progress: bool,
    /// The peer sent again a message we already processed.
    peer_retransmitted: bool,
    /// We have records to acknowledge now.
    send_ack: bool,
    /// We wrote a new flight that must be sent.
    new_flight: bool,
    /// The byte range of the content of an application data record in the receive buffer.
    app_data: Option<(usize, usize)>,
}

/// The state that only exists while the handshake runs.
struct HandshakeContext<'c, CipherSuite: DtlsCipherSuite, Verifier> {
    hello: ClientHello<'c, CipherSuite>,
    transcript: CipherSuite::Hash,
    key_schedule: KeySchedule<CipherSuite>,
    verifier: Verifier,
    client_cert: Option<Certificate<&'c [u8]>>,
    private_key: Option<&'c PrivateKey>,
    server_auth: ServerAuth,
    certificate_request: Option<CertificateRequest>,
    encrypted_extensions: bool,
    retried: bool,
    cookie: Vec<u8, MAX_COOKIE_LEN>,
}

/// The handshake messages one side reads while its handshake runs: the client reads the
/// server's, the server reads the client's.
trait HandshakeRole<CipherSuite: DtlsCipherSuite> {
    fn on_message(
        &mut self,
        engine: &mut Engine<CipherSuite>,
        message: &[u8],
        epoch: u64,
        tx: &mut [u8],
        out: &mut Outcome,
    ) -> Result<(), TlsError>;
}

impl<CipherSuite: DtlsCipherSuite, Verifier: TlsVerifier<CipherSuite>> HandshakeRole<CipherSuite>
    for HandshakeContext<'_, CipherSuite, Verifier>
{
    fn on_message(
        &mut self,
        engine: &mut Engine<CipherSuite>,
        message: &[u8],
        epoch: u64,
        tx: &mut [u8],
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        match engine.phase {
            Phase::WaitServerHello => {
                if message[0] != HANDSHAKE_SERVER_HELLO || epoch != 0 {
                    return Err(unexpected_message());
                }
                engine.handle_server_hello(message, tx, self, out)
            }
            Phase::WaitServerFlight => {
                if epoch != 2 {
                    return Err(unexpected_message());
                }
                engine.handle_server_flight(message, tx, self, out)
            }
            _ => Err(unexpected_message()),
        }
    }
}

/// Used once the handshake is over: any handshake message other than the post-handshake ones
/// is unexpected.
struct NoHandshake;

impl<CipherSuite: DtlsCipherSuite> HandshakeRole<CipherSuite> for NoHandshake {
    fn on_message(
        &mut self,
        _engine: &mut Engine<CipherSuite>,
        _message: &[u8],
        _epoch: u64,
        _tx: &mut [u8],
        _out: &mut Outcome,
    ) -> Result<(), TlsError> {
        Err(unexpected_message())
    }
}

/// Which end of the connection we are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Client,
    Server,
}

/// The protocol state of a connection, apart from its buffers and I/O.
struct Engine<CipherSuite: DtlsCipherSuite> {
    role: Role,
    phase: Phase,
    plaintext_seq: u64,
    read_handshake: Option<Epoch<CipherSuite>>,
    read_application: Option<Epoch<CipherSuite>>,
    read_previous: Option<Epoch<CipherSuite>>,
    write_handshake: Option<Epoch<CipherSuite>>,
    write_application: Option<Epoch<CipherSuite>>,
    key_update_pending: bool,
    reassembler: Reassembler,
    next_send_seq: u16,
    flight: Flight,
    /// Incremented each time a new flight is written.
    flight_generation: u32,
    to_ack: Vec<RecordNumber, 32>,
    rx_len: usize,
    rx_pos: usize,
    /// Socket timeouts to wait before resending the current flight.
    backoff: u8,
    /// Socket timeouts since the flight was last sent.
    waited: u8,
    retransmissions: u8,
}

fn unexpected_message() -> TlsError {
    TlsError::AbortHandshake(AlertLevel::Fatal, AlertDescription::UnexpectedMessage)
}

fn decode_error() -> TlsError {
    TlsError::AbortHandshake(AlertLevel::Fatal, AlertDescription::DecodeError)
}

impl<CipherSuite: DtlsCipherSuite> Engine<CipherSuite> {
    fn new() -> Self {
        Self {
            role: Role::Client,
            phase: Phase::Idle,
            plaintext_seq: 0,
            read_handshake: None,
            read_application: None,
            read_previous: None,
            write_handshake: None,
            write_application: None,
            key_update_pending: false,
            reassembler: Reassembler::new(),
            next_send_seq: 0,
            flight: Flight::new(),
            flight_generation: 0,
            to_ack: Vec::new(),
            rx_len: 0,
            rx_pos: 0,
            backoff: 1,
            waited: 0,
            retransmissions: 0,
        }
    }

    /// Start writing a new flight, which replaces and implicitly acknowledges the previous one.
    fn flight_begin(&mut self, protection: Protection) {
        self.flight.end = 0;
        self.flight.messages.clear();
        self.flight.records.clear();
        self.flight.protection = protection;
        self.flight.round = 0;
        self.flight.active = true;
        self.flight_generation = self.flight_generation.wrapping_add(1);
        self.to_ack.clear();
    }

    /// Append a message to the flight. `encode` writes it in TLS 1.3 format; the transcript, if
    /// given, is updated with it.
    fn flight_push(
        &mut self,
        tx: &mut [u8],
        transcript: Option<&mut CipherSuite::Hash>,
        encode: impl FnOnce(&mut CryptoBuffer<'_>) -> Result<(), TlsError>,
    ) -> Result<(), TlsError> {
        let start = self.flight.end;
        let mut buf = CryptoBuffer::wrap(tx.get_mut(start..).ok_or(TlsError::InsufficientSpace)?);
        encode(&mut buf).map_err(|e| match e {
            TlsError::EncodeError => TlsError::InsufficientSpace,
            e => e,
        })?;
        let len = buf.len();
        if let Some(transcript) = transcript {
            transcript.update(&tx[start..start + len]);
        }
        self.flight
            .messages
            .push(FlightMessage {
                start,
                len,
                seq: self.next_send_seq,
                protection: self.flight.protection,
            })
            .map_err(|_| TlsError::InternalError)?;
        self.next_send_seq = self.next_send_seq.wrapping_add(1);
        self.flight.end += len;
        Ok(())
    }

    /// Protect a record of `content_len` bytes, whose content is already in place at
    /// `out[protection.content_offset()..]`.
    fn seal(
        &mut self,
        protection: Protection,
        content_type: ContentType,
        out: &mut [u8],
        content_len: usize,
    ) -> Result<(usize, RecordNumber), TlsError> {
        match protection {
            Protection::Plaintext => {
                let seq = self.plaintext_seq;
                record::write_plaintext_header(out, content_type, seq, content_len)?;
                self.plaintext_seq += 1;
                Ok((
                    PLAINTEXT_HEADER_LEN + content_len,
                    RecordNumber { epoch: 0, seq },
                ))
            }
            Protection::Handshake => {
                let epoch = self
                    .write_handshake
                    .as_mut()
                    .ok_or(TlsError::InternalError)?;
                let (len, seq) = epoch.seal(content_type, out, content_len)?;
                Ok((
                    len,
                    RecordNumber {
                        epoch: epoch.epoch,
                        seq,
                    },
                ))
            }
            Protection::Application => {
                let epoch = self
                    .write_application
                    .as_mut()
                    .ok_or(TlsError::InternalError)?;
                let (len, seq) = epoch.seal(content_type, out, content_len)?;
                Ok((
                    len,
                    RecordNumber {
                        epoch: epoch.epoch,
                        seq,
                    },
                ))
            }
        }
    }

    /// The protection for records that are not part of a flight, such as ACKs and alerts.
    fn current_protection(&self) -> Protection {
        if self.write_application.is_some()
            && matches!(
                self.phase,
                Phase::WaitAck | Phase::Connected | Phase::Closed
            )
        {
            Protection::Application
        } else if self.write_handshake.is_some() {
            Protection::Handshake
        } else {
            Protection::Plaintext
        }
    }

    fn read_epoch(&mut self, bits: u8) -> Option<&mut Epoch<CipherSuite>> {
        let matches = |e: &Option<Epoch<CipherSuite>>| {
            e.as_ref().is_some_and(|e| (e.epoch & 0b11) as u8 == bits)
        };
        if matches(&self.read_application) {
            self.read_application.as_mut()
        } else if matches(&self.read_previous) {
            self.read_previous.as_mut()
        } else if matches(&self.read_handshake) {
            self.read_handshake.as_mut()
        } else {
            None
        }
    }

    /// Process the records left in the receive buffer. When `deliver` is set, stop at the first
    /// application data record and report it; otherwise application data is dropped.
    fn process<H: HandshakeRole<CipherSuite>>(
        &mut self,
        rx: &mut [u8],
        handshake_buf: &mut [u8],
        tx: &mut [u8],
        mut hs: Option<&mut H>,
        deliver: bool,
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        while self.rx_pos < self.rx_len {
            let Some((raw, next)) = record::next_record(&rx[..self.rx_len], self.rx_pos) else {
                // The rest of the datagram cannot be parsed: drop it (RFC 9147, Section 4.5.2).
                self.rx_pos = self.rx_len;
                break;
            };
            self.rx_pos = next;
            match raw {
                RawRecord::Plaintext {
                    content_type,
                    epoch,
                    seq,
                    start,
                    end,
                } => {
                    if epoch != 0 {
                        continue;
                    }
                    let number = RecordNumber { epoch: 0, seq };
                    self.handle_content(
                        content_type,
                        number,
                        &rx[start..end],
                        handshake_buf,
                        tx,
                        hs.as_deref_mut(),
                        out,
                    )?;
                }
                RawRecord::Ciphertext {
                    epoch_bits,
                    long_sequence,
                    header_start,
                    payload_start,
                    end,
                } => {
                    let Some(epoch) = self.read_epoch(epoch_bits) else {
                        continue;
                    };
                    let (header, payload) =
                        rx[header_start..end].split_at_mut(payload_start - header_start);
                    let Some(seq) = epoch.unmask_sequence(header, payload, long_sequence) else {
                        continue;
                    };
                    if !epoch.window.is_fresh(seq) {
                        trace!("DTLS: dropping a replayed record");
                        continue;
                    }
                    // A record that does not authenticate is dropped silently (RFC 9147,
                    // Section 4.5.2).
                    let Ok((content_type, len)) = epoch.open(seq, header, payload) else {
                        trace!("DTLS: dropping a record that does not authenticate");
                        continue;
                    };
                    epoch.window.accept(seq);
                    let number = RecordNumber {
                        epoch: epoch.epoch,
                        seq,
                    };
                    if content_type == ContentType::ApplicationData {
                        if number.epoch < 3 {
                            // Application data is never protected with handshake keys.
                            continue;
                        }
                        out.progress = true;
                        if deliver && self.phase == Phase::Connected {
                            out.app_data = Some((payload_start, len));
                            return Ok(());
                        }
                        debug!("DTLS: dropping application data received during the handshake");
                        continue;
                    }
                    let (_, payload) = rx[header_start..end].split_at(payload_start - header_start);
                    self.handle_content(
                        content_type,
                        number,
                        &payload[..len],
                        handshake_buf,
                        tx,
                        hs.as_deref_mut(),
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_content<H: HandshakeRole<CipherSuite>>(
        &mut self,
        content_type: ContentType,
        number: RecordNumber,
        content: &[u8],
        handshake_buf: &mut [u8],
        tx: &mut [u8],
        mut hs: Option<&mut H>,
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        match content_type {
            ContentType::Handshake => {
                let generation = self.flight_generation;
                let mut ackable = true;
                let mut pos = 0;
                loop {
                    let fragment = match handshake::next_fragment(content, &mut pos) {
                        Ok(Some(fragment)) => fragment,
                        Ok(None) => break,
                        Err(e) => {
                            if number.epoch == 0 {
                                // Unauthenticated garbage: drop the rest of the record.
                                ackable = false;
                                break;
                            }
                            return Err(e);
                        }
                    };
                    match self
                        .reassembler
                        .add(&fragment, number.epoch, handshake_buf)?
                    {
                        FragmentOutcome::Accepted => {
                            out.progress = true;
                            if let Some((len, epoch)) = self.reassembler.complete() {
                                self.reassembler.advance();
                                self.handle_message(
                                    &handshake_buf[..len],
                                    epoch,
                                    tx,
                                    hs.as_deref_mut(),
                                    out,
                                )?;
                            }
                        }
                        FragmentOutcome::Duplicate => {
                            out.progress = true;
                            out.peer_retransmitted = true;
                            if self.phase == Phase::Connected {
                                // The peer missed our ACK of a post-handshake message.
                                out.send_ack = true;
                            }
                        }
                        FragmentOutcome::Dropped => ackable = false,
                    }
                }
                // During the handshake, a new flight of ours acknowledges this record
                // implicitly. Post-handshake messages are always acknowledged explicitly
                // (RFC 9147, Section 8), even when we answer a KeyUpdate with our own.
                let implicit = generation != self.flight_generation
                    && self.phase != Phase::Connected
                    && number.epoch < 3;
                // A ClientHello retransmitted after the handshake is not acknowledged.
                let stale_hello = number.epoch == 0 && self.phase == Phase::Connected;
                if ackable && !implicit && !stale_hello {
                    let _ = self.to_ack.push(number);
                }
            }
            ContentType::Alert => {
                // Once we share keys with the server, an alert in the clear proves nothing.
                if number.epoch == 0 && self.read_handshake.is_some() {
                    return Ok(());
                }
                if content.len() != 2 {
                    return Err(decode_error());
                }
                let level = AlertLevel::of(content[0]).ok_or(TlsError::DecodeError)?;
                let description = AlertDescription::of(content[1]).ok_or(TlsError::DecodeError)?;
                if let AlertDescription::CloseNotify = description {
                    self.phase = Phase::Closed;
                    return Err(TlsError::ConnectionClosed);
                }
                self.phase = Phase::Closed;
                return Err(TlsError::HandshakeAborted(level, description));
            }
            ContentType::Ack => {
                if number.epoch == 0 {
                    return Ok(());
                }
                out.progress = true;
                if !self.flight.active {
                    return Ok(());
                }
                let mut complete = false;
                let flight = &mut self.flight;
                handshake::parse_ack(content, |acked| {
                    if flight.ack(acked) {
                        complete = true;
                    }
                })?;
                if complete && matches!(self.phase, Phase::WaitAck | Phase::Connected) {
                    self.flight_acknowledged()?;
                }
            }
            ContentType::ChangeCipherSpec | ContentType::ApplicationData => {}
        }
        Ok(())
    }

    /// The peer has our whole flight.
    fn flight_acknowledged(&mut self) -> Result<(), TlsError> {
        self.flight.active = false;
        self.flight.end = 0;
        self.flight.messages.clear();
        self.flight.records.clear();
        match self.phase {
            Phase::WaitAck => {
                debug!("DTLS handshake complete");
                self.phase = Phase::Connected;
                self.read_handshake = None;
                self.write_handshake = None;
            }
            Phase::Connected if self.key_update_pending => {
                // RFC 9147, Section 8: switch to the new keys once the KeyUpdate is acknowledged.
                let current = self
                    .write_application
                    .as_ref()
                    .ok_or(TlsError::InternalError)?;
                let secret = key_schedule::next_traffic_secret::<CipherSuite>(&current.secret)?;
                self.write_application = Some(Epoch::new(current.epoch + 1, &secret)?);
                self.key_update_pending = false;
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_message<H: HandshakeRole<CipherSuite>>(
        &mut self,
        message: &[u8],
        epoch: u64,
        tx: &mut [u8],
        hs: Option<&mut H>,
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        let msg_type = message[0];
        trace!("DTLS: handshake message {} in epoch {}", msg_type, epoch);
        match self.phase {
            Phase::WaitServerHello | Phase::WaitServerFlight | Phase::WaitClientFlight => {
                let hs = hs.ok_or(TlsError::InternalError)?;
                hs.on_message(self, message, epoch, tx, out)
            }
            Phase::WaitAck | Phase::Connected => {
                if epoch < 3 {
                    return Err(unexpected_message());
                }
                match msg_type {
                    HANDSHAKE_NEW_SESSION_TICKET if self.role == Role::Client => {
                        // We do not resume sessions. A ticket needs the client's Finished, so it
                        // also confirms the server has our flight.
                        out.send_ack = true;
                        if self.phase == Phase::WaitAck {
                            self.flight_acknowledged()?;
                        }
                        Ok(())
                    }
                    HANDSHAKE_KEY_UPDATE if self.phase == Phase::Connected => {
                        self.handle_key_update(message, epoch, tx, out)
                    }
                    _ => Err(unexpected_message()),
                }
            }
            Phase::Idle | Phase::WaitClientHello | Phase::Closed => Err(unexpected_message()),
        }
    }

    fn handle_server_hello<Verifier>(
        &mut self,
        message: &[u8],
        tx: &mut [u8],
        hs: &mut HandshakeContext<'_, CipherSuite, Verifier>,
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        match handshake::parse_server_hello::<CipherSuite>(&message[TLS_HANDSHAKE_HEADER_LEN..])? {
            ServerHelloKind::Retry {
                cookie,
                selected_group,
            } => {
                if hs.retried {
                    return Err(unexpected_message());
                }
                if selected_group.is_some() {
                    // We offer one key share per group we support, so a request for another
                    // share is either a server we cannot satisfy or a protocol error.
                    warn!("DTLS HelloRetryRequest asks for a key share we cannot provide");
                    return Err(TlsError::AbortHandshake(
                        AlertLevel::Fatal,
                        AlertDescription::HandshakeFailure,
                    ));
                }
                let cookie = cookie.ok_or(TlsError::AbortHandshake(
                    AlertLevel::Fatal,
                    AlertDescription::IllegalParameter,
                ))?;
                hs.cookie.clear();
                hs.cookie
                    .extend_from_slice(cookie)
                    .map_err(|_| TlsError::InsufficientSpace)?;
                hs.retried = true;

                // RFC 8446, Section 4.4.1: the first ClientHello is replaced by its hash.
                let first_hello = hs.transcript.clone().finalize();
                let hash_len = first_hello.as_ref().len() as u8;
                hs.transcript = CipherSuite::Hash::new();
                hs.transcript
                    .update(&[HANDSHAKE_MESSAGE_HASH, 0, 0, hash_len]);
                hs.transcript.update(first_hello.as_ref());
                hs.transcript.update(message);

                debug!("DTLS: answering a HelloRetryRequest with its cookie");
                self.flight_begin(Protection::Plaintext);
                let hello = &hs.hello;
                let cookie = &hs.cookie;
                self.flight_push(tx, Some(&mut hs.transcript), |buf| {
                    handshake::encode_client_hello(hello, Some(cookie), buf)
                })?;
                out.new_flight = true;
                Ok(())
            }
            ServerHelloKind::Hello(server_hello) => {
                if server_hello.selected_psk_identity().is_some() {
                    return Err(TlsError::AbortHandshake(
                        AlertLevel::Fatal,
                        AlertDescription::IllegalParameter,
                    ));
                }
                let shared = server_hello
                    .calculate_shared_secret(
                        &hs.hello.secret,
                        #[cfg(feature = "mlkem")]
                        &hs.hello.kem,
                    )
                    .ok_or(TlsError::InvalidKeyShare)?;
                hs.transcript.update(message);
                hs.key_schedule.handshake(&shared, &hs.transcript)?;
                self.read_handshake = Some(Epoch::new(2, &hs.key_schedule.server_handshake)?);
                self.write_handshake = Some(Epoch::new(2, &hs.key_schedule.client_handshake)?);
                self.phase = Phase::WaitServerFlight;
                Ok(())
            }
        }
    }

    fn handle_server_flight<Verifier: TlsVerifier<CipherSuite>>(
        &mut self,
        message: &[u8],
        tx: &mut [u8],
        hs: &mut HandshakeContext<'_, CipherSuite, Verifier>,
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        let mut buf = ParseBuffer::new(message);
        let server_handshake = ServerHandshake::<CipherSuite>::read(&mut buf, &mut hs.transcript)?;
        if !buf.is_empty() {
            return Err(decode_error());
        }
        let first = matches!(server_handshake, ServerHandshake::EncryptedExtensions(_));
        if first == hs.encrypted_extensions {
            // EncryptedExtensions comes first, and once.
            return Err(unexpected_message());
        }
        match server_handshake {
            ServerHandshake::EncryptedExtensions(_) => hs.encrypted_extensions = true,
            ServerHandshake::CertificateRequest(request) => {
                if hs.server_auth != ServerAuth::None || hs.certificate_request.is_some() {
                    return Err(unexpected_message());
                }
                hs.certificate_request = Some(request.try_into()?);
            }
            ServerHandshake::Certificate(certificate) => {
                if hs.server_auth != ServerAuth::None {
                    return Err(unexpected_message());
                }
                hs.verifier
                    .verify_certificate(&hs.transcript, certificate)?;
                hs.server_auth = ServerAuth::Certificate;
                debug!("DTLS: certificate verified");
            }
            ServerHandshake::CertificateVerify(verify) => {
                if hs.server_auth != ServerAuth::Certificate {
                    return Err(unexpected_message());
                }
                hs.verifier.verify_signature(verify)?;
                hs.server_auth = ServerAuth::Signed;
                debug!("DTLS: signature verified");
            }
            ServerHandshake::Finished(finished) => {
                if hs.server_auth != ServerAuth::Signed {
                    warn!("DTLS: Finished before the server authenticated");
                    return Err(unexpected_message());
                }
                let hash = finished.hash.ok_or(TlsError::InternalError)?;
                if !key_schedule::verify_finished::<CipherSuite>(
                    &hs.key_schedule.server_handshake,
                    &hash,
                    finished.verify.as_ref(),
                )? {
                    warn!("DTLS: server Finished does not verify");
                    return Err(TlsError::AbortHandshake(
                        AlertLevel::Fatal,
                        AlertDescription::DecryptError,
                    ));
                }
                hs.key_schedule.application(&hs.transcript)?;
                self.read_application = Some(Epoch::new(3, &hs.key_schedule.server_application)?);
                self.write_client_flight(tx, hs)?;
                self.write_application = Some(Epoch::new(3, &hs.key_schedule.client_application)?);
                self.phase = Phase::WaitAck;
                out.new_flight = true;
            }
            _ => return Err(unexpected_message()),
        }
        Ok(())
    }

    /// Write the client's second flight: `Certificate` and `CertificateVerify` when the server
    /// asked for them, and `Finished`.
    fn write_client_flight<Verifier>(
        &mut self,
        tx: &mut [u8],
        hs: &mut HandshakeContext<'_, CipherSuite, Verifier>,
    ) -> Result<(), TlsError> {
        self.flight_begin(Protection::Handshake);
        if let Some(request) = &hs.certificate_request {
            let mut certificate = CertificateRef::with_context(&request.request_context);
            if let Some(cert) = &hs.client_cert {
                certificate.add(cert.into())?;
            }
            self.flight_push(tx, Some(&mut hs.transcript), |buf| {
                ClientHandshake::<CipherSuite>::ClientCert(certificate).encode(buf)
            })?;

            if hs.client_cert.is_some() {
                let key = hs.private_key.ok_or(TlsError::InvalidPrivateKey)?;
                let message = certificate_verify_message(
                    b"TLS 1.3, client CertificateVerify\x00",
                    hs.transcript.clone().finalize().as_ref(),
                )?;
                let mut signature = Vec::new();
                key.sign(&message, &mut signature)?;
                let verify = CertificateVerify {
                    signature_scheme: key.signature_scheme(),
                    signature,
                };
                self.flight_push(tx, Some(&mut hs.transcript), |buf| {
                    ClientHandshake::<CipherSuite>::ClientCertVerify(verify).encode(buf)
                })?;
            }
        }

        let verify = key_schedule::finished_verify_data::<CipherSuite>(
            &hs.key_schedule.client_handshake,
            &hs.transcript,
        )?;
        self.flight_push(tx, Some(&mut hs.transcript), |buf| {
            ClientHandshake::<CipherSuite>::Finished(Finished { verify, hash: None }).encode(buf)
        })
    }

    fn handle_key_update(
        &mut self,
        message: &[u8],
        epoch: u64,
        tx: &mut [u8],
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        let body = &message[TLS_HANDSHAKE_HEADER_LEN..];
        let request_update = match body {
            [0] => false,
            [1] => true,
            _ => return Err(decode_error()),
        };
        let current = self
            .read_application
            .as_ref()
            .ok_or(TlsError::InternalError)?;
        if current.epoch != epoch {
            return Err(unexpected_message());
        }
        let secret = key_schedule::next_traffic_secret::<CipherSuite>(&current.secret)?;
        let next = Epoch::new(current.epoch + 1, &secret)?;
        debug!("DTLS: peer moves to epoch {}", next.epoch);
        // Keep the old keys for records still in flight.
        self.read_previous = self.read_application.replace(next);
        out.send_ack = true;

        if request_update && !self.key_update_pending && !self.flight.active {
            self.flight_begin(Protection::Application);
            self.flight_push(tx, None, |buf| {
                buf.extend_from_slice(&[HANDSHAKE_KEY_UPDATE, 0, 0, 1, 0])
            })?;
            self.key_update_pending = true;
            out.new_flight = true;
        }
        Ok(())
    }
}

/// A DTLS 1.3 client connection over a [`DatagramSocket`].
///
/// It needs three buffers:
///
/// - `rx_buf` receives one datagram at a time, so it must hold the largest datagram the server
///   sends. 2048 bytes is plenty for usual paths.
/// - `tx_buf` holds our current flight of handshake messages, followed by the datagram being
///   built. It must hold the `ClientHello` (around 250 bytes, 1.5 kB with ML-KEM), or the client
///   certificate when one is used, plus one MTU.
/// - `handshake_buf` reassembles one handshake message from the server at a time. It must hold
///   the largest one, usually the server's `Certificate`: 4 kB suits most certificate chains.
pub struct DtlsConnection<'a, Socket, CipherSuite>
where
    CipherSuite: DtlsCipherSuite,
{
    socket: Socket,
    config: DtlsConfig,
    rx: &'a mut [u8],
    tx: &'a mut [u8],
    handshake_buf: &'a mut [u8],
    engine: Engine<CipherSuite>,
}

impl<'a, Socket, CipherSuite> DtlsConnection<'a, Socket, CipherSuite>
where
    Socket: DatagramSocket,
    CipherSuite: DtlsCipherSuite,
{
    /// Create a connection over `socket`. Give the socket a receive timeout: see the module
    /// documentation.
    pub fn new(
        socket: Socket,
        config: DtlsConfig,
        rx_buf: &'a mut [u8],
        tx_buf: &'a mut [u8],
        handshake_buf: &'a mut [u8],
    ) -> Self {
        Self {
            socket,
            config,
            rx: rx_buf,
            tx: tx_buf,
            handshake_buf,
            engine: Engine::new(),
        }
    }

    /// Run the handshake. Returns once the server has confirmed it has our `Finished`.
    ///
    /// The `TlsConfig` of the context supplies the server name, ALPN protocols, signature schemes
    /// and key share groups; the verifier checks the server's certificate, as for TLS.
    pub async fn open<Verifier>(
        &mut self,
        context: TlsContext<'_, Verifier>,
    ) -> Result<(), TlsError>
    where
        Verifier: TlsVerifier<CipherSuite>,
    {
        if self.engine.phase != Phase::Idle {
            return Err(TlsError::InternalError);
        }
        let TlsContext {
            config,
            mut verifier,
            client_cert,
            private_key,
        } = context;
        if config.psk.is_some() {
            // Pre-shared keys are not supported over DTLS yet.
            return Err(TlsError::Unimplemented);
        }
        if let Some(server_name) = config.server_name {
            verifier.set_hostname_verification(server_name)?;
        }

        let mut hs = HandshakeContext {
            hello: ClientHello::<CipherSuite>::new(config)?,
            transcript: CipherSuite::Hash::new(),
            key_schedule: KeySchedule::new(),
            verifier,
            client_cert,
            private_key,
            server_auth: ServerAuth::None,
            certificate_request: None,
            encrypted_extensions: false,
            retried: false,
            cookie: Vec::new(),
        };

        self.engine.flight_begin(Protection::Plaintext);
        let hello = &hs.hello;
        self.engine
            .flight_push(self.tx, Some(&mut hs.transcript), |buf| {
                handshake::encode_client_hello(hello, None, buf)
            })?;
        self.engine.phase = Phase::WaitServerHello;

        let result = self.handshake(&mut hs).await;
        if let Err(e) = result {
            if let TlsError::AbortHandshake(level, description) = e {
                let _ = self.send_alert(level, description).await;
            }
            self.engine.phase = Phase::Closed;
        }
        result
    }

    async fn handshake<H: HandshakeRole<CipherSuite>>(
        &mut self,
        hs: &mut H,
    ) -> Result<(), TlsError> {
        self.start_flight().await?;
        let mut junk = 0u8;
        while self.engine.phase != Phase::Connected {
            match self.socket.recv(self.rx).await {
                Ok(len) => {
                    self.engine.rx_len = len;
                    self.engine.rx_pos = 0;
                    let mut out = Outcome::default();
                    self.engine.process(
                        self.rx,
                        self.handshake_buf,
                        self.tx,
                        Some(&mut *hs),
                        false,
                        &mut out,
                    )?;
                    if out.progress {
                        junk = 0;
                    } else {
                        junk += 1;
                    }
                    self.react(&out).await?;
                    if junk >= 8 {
                        // Unrelated datagrams keep restarting the timer: count them as a timeout.
                        junk = 0;
                        self.on_timeout().await?;
                    }
                }
                Err(e) if e.kind() == ErrorKind::TimedOut => self.on_tick().await?,
                Err(e) => return Err(TlsError::Io(e.kind())),
            }
        }
        Ok(())
    }

    /// Send what processing a datagram calls for.
    async fn react(&mut self, out: &Outcome) -> Result<(), TlsError> {
        if out.new_flight {
            self.start_flight().await?;
            // Records of a post-handshake message still need their own ACK; during the
            // handshake the new flight acknowledged them and nothing is left to send.
            if out.send_ack {
                self.send_ack().await?;
            }
            return Ok(());
        }
        if out.peer_retransmitted {
            // The peer did not get our last flight, or our ACK.
            match self.engine.phase {
                Phase::WaitServerFlight => {
                    if !self.engine.to_ack.is_empty() {
                        self.send_ack().await?;
                    }
                }
                Phase::WaitAck | Phase::WaitClientFlight => self.send_flight().await?,
                _ => {}
            }
        }
        if out.send_ack {
            self.send_ack().await?;
        }
        Ok(())
    }

    /// The socket's receive timed out.
    async fn on_tick(&mut self) -> Result<(), TlsError> {
        self.engine.waited = self.engine.waited.saturating_add(1);
        if self.engine.waited >= self.engine.backoff {
            self.on_timeout().await
        } else {
            Ok(())
        }
    }

    /// Nothing came back in time: resend the flight, and wait longer next time.
    async fn on_timeout(&mut self) -> Result<(), TlsError> {
        self.engine.waited = 0;
        if self.engine.retransmissions >= self.config.max_retransmissions {
            warn!(
                "DTLS: giving up after {} retransmissions",
                self.engine.retransmissions
            );
            return Err(TlsError::Timeout);
        }
        self.engine.retransmissions += 1;
        self.engine.backoff = self
            .engine
            .backoff
            .saturating_mul(2)
            .min(self.config.max_backoff);
        if self.engine.phase == Phase::WaitServerFlight && !self.engine.to_ack.is_empty() {
            // Part of the server's flight arrived: tell it which part (RFC 9147, Section 7.1).
            self.send_ack().await
        } else {
            self.send_flight().await
        }
    }

    /// Send a new flight for the first time, resetting the wait before a resend.
    async fn start_flight(&mut self) -> Result<(), TlsError> {
        self.engine.backoff = 1;
        self.engine.waited = 0;
        self.engine.retransmissions = 0;
        self.send_flight().await
    }

    /// Send (again) every message of the current flight, fragmenting them to fit the MTU and
    /// packing records into as few datagrams as possible.
    async fn send_flight(&mut self) -> Result<(), TlsError> {
        let Self {
            socket,
            config,
            tx,
            engine,
            ..
        } = self;
        if !engine.flight.active {
            return Ok(());
        }
        engine.flight.round = engine.flight.round.wrapping_add(1);
        let (store, datagram) = tx.split_at_mut(engine.flight.end);
        let mtu = config.mtu.min(datagram.len());
        let mut pos = 0;
        for i in 0..engine.flight.messages.len() {
            let message = engine.flight.messages[i];
            if engine.flight.message_acked(i as u8) {
                continue;
            }
            let protection = message.protection;
            let overhead = protection.overhead() + HANDSHAKE_HEADER_LEN;
            let msg_type = store[message.start];
            let body =
                &store[message.start + TLS_HANDSHAKE_HEADER_LEN..message.start + message.len];
            let mut offset = 0;
            loop {
                if pos + overhead >= mtu {
                    socket
                        .send(&datagram[..pos])
                        .await
                        .map_err(|e| TlsError::Io(e.kind()))?;
                    pos = 0;
                }
                if overhead >= mtu {
                    return Err(TlsError::InsufficientSpace);
                }
                let fragment_len = (mtu - pos - overhead).min(body.len() - offset);
                let content = pos + protection.content_offset();
                handshake::write_fragment_header(
                    &mut datagram[content..],
                    msg_type,
                    body.len(),
                    message.seq,
                    offset,
                    fragment_len,
                );
                datagram
                    [content + HANDSHAKE_HEADER_LEN..content + HANDSHAKE_HEADER_LEN + fragment_len]
                    .copy_from_slice(&body[offset..offset + fragment_len]);
                let (len, number) = engine.seal(
                    protection,
                    ContentType::Handshake,
                    &mut datagram[pos..],
                    HANDSHAKE_HEADER_LEN + fragment_len,
                )?;
                engine.flight.log(number, i as u8);
                pos += len;
                offset += fragment_len;
                if offset >= body.len() {
                    break;
                }
            }
        }
        if pos > 0 {
            socket
                .send(&datagram[..pos])
                .await
                .map_err(|e| TlsError::Io(e.kind()))?;
        }
        Ok(())
    }

    /// Acknowledge the records collected so far (RFC 9147, Section 7).
    async fn send_ack(&mut self) -> Result<(), TlsError> {
        let protection = self.engine.current_protection();
        if protection == Protection::Plaintext || self.engine.to_ack.is_empty() {
            return Ok(());
        }
        let Self {
            socket,
            config,
            tx,
            engine,
            ..
        } = self;
        let datagram = &mut tx[engine.flight.end..];
        let mtu = config.mtu.min(datagram.len());
        // As many record numbers as fit one datagram.
        let fit = (mtu.saturating_sub(CIPHERTEXT_OVERHEAD + 2)) / 16;
        let count = engine.to_ack.len().min(fit);
        let content = CIPHERTEXT_HEADER_LEN;
        let len = handshake::encode_ack(&engine.to_ack[..count], &mut datagram[content..mtu])?;
        let (len, _) = engine.seal(protection, ContentType::Ack, datagram, len)?;
        socket
            .send(&datagram[..len])
            .await
            .map_err(|e| TlsError::Io(e.kind()))?;
        engine.to_ack.clear();
        Ok(())
    }

    async fn send_alert(
        &mut self,
        level: AlertLevel,
        description: AlertDescription,
    ) -> Result<(), TlsError> {
        let protection = self.engine.current_protection();
        let Self {
            socket, tx, engine, ..
        } = self;
        let datagram = &mut tx[engine.flight.end..];
        let content = protection.content_offset();
        if datagram.len() < content + 2 + CIPHERTEXT_OVERHEAD {
            return Err(TlsError::InsufficientSpace);
        }
        datagram[content] = level as u8;
        datagram[content + 1] = description as u8;
        let (len, _) = engine.seal(protection, ContentType::Alert, datagram, 2)?;
        socket
            .send(&datagram[..len])
            .await
            .map_err(|e| TlsError::Io(e.kind()))
    }

    /// Send `data` as one application data record in one datagram.
    ///
    /// DTLS does not retransmit application data: like the datagram it travels in, it may be
    /// lost, duplicated or reordered on the way. At most the MTU minus 22 bytes fits.
    pub async fn send(&mut self, data: &[u8]) -> Result<(), TlsError> {
        if self.engine.phase != Phase::Connected {
            return Err(TlsError::MissingHandshake);
        }
        let Self {
            socket,
            config,
            tx,
            engine,
            ..
        } = self;
        let datagram = &mut tx[engine.flight.end..];
        let mtu = config.mtu.min(datagram.len());
        if CIPHERTEXT_OVERHEAD + data.len() > mtu {
            return Err(TlsError::InsufficientSpace);
        }
        datagram[CIPHERTEXT_HEADER_LEN..CIPHERTEXT_HEADER_LEN + data.len()].copy_from_slice(data);
        let (len, _) = engine.seal(
            Protection::Application,
            ContentType::ApplicationData,
            datagram,
            data.len(),
        )?;
        socket
            .send(&datagram[..len])
            .await
            .map_err(|e| TlsError::Io(e.kind()))
    }

    /// Receive the content of the next application data record into `buf`, and return its
    /// length.
    ///
    /// Meanwhile, this acknowledges the server's `NewSessionTicket` and `KeyUpdate` messages and
    /// retransmits our own `KeyUpdate`. Returns [`TlsError::ConnectionClosed`] once the server
    /// sends `close_notify`. A record larger than `buf` is dropped with
    /// [`TlsError::InsufficientSpace`].
    pub async fn recv(&mut self, buf: &mut [u8]) -> Result<usize, TlsError> {
        loop {
            match self.engine.phase {
                Phase::Connected => {}
                Phase::Closed => return Err(TlsError::ConnectionClosed),
                _ => return Err(TlsError::MissingHandshake),
            }
            if self.engine.rx_pos < self.engine.rx_len {
                let mut out = Outcome::default();
                self.engine.process(
                    self.rx,
                    self.handshake_buf,
                    self.tx,
                    None::<&mut NoHandshake>,
                    true,
                    &mut out,
                )?;
                self.react(&out).await?;
                if let Some((start, len)) = out.app_data {
                    let data = &self.rx[start..start + len];
                    let dest = buf.get_mut(..len).ok_or(TlsError::InsufficientSpace)?;
                    dest.copy_from_slice(data);
                    return Ok(len);
                }
                continue;
            }

            let len = match self.socket.recv(self.rx).await {
                Ok(len) => len,
                // A flight of ours is still unacknowledged: resend it when it is time.
                Err(e) if e.kind() == ErrorKind::TimedOut && self.engine.flight.active => {
                    self.on_tick().await?;
                    continue;
                }
                // Otherwise the timeout is the caller's, as for TLS: calling `recv` again is
                // safe.
                Err(e) => return Err(TlsError::Io(e.kind())),
            };
            self.engine.rx_len = len;
            self.engine.rx_pos = 0;
        }
    }

    /// Send `close_notify` and close the connection. Further sends and receives fail.
    pub async fn close(&mut self) -> Result<(), TlsError> {
        let result = if self.engine.phase == Phase::Connected {
            self.send_alert(AlertLevel::Warning, AlertDescription::CloseNotify)
                .await
        } else {
            Ok(())
        };
        self.engine.phase = Phase::Closed;
        result
    }

    /// Whether the handshake has completed and the connection is open.
    pub fn is_open(&self) -> bool {
        self.engine.phase == Phase::Connected
    }

    /// Give back the socket.
    pub fn free(self) -> Socket {
        self.socket
    }
}

#[cfg(test)]
mod test_server;
