//! The server end of a DTLS 1.3 connection: [`DtlsConnection::accept`].
//!
//! The server authenticates with a certificate and a private key. Before it does any work for
//! a client, it answers the client's first `ClientHello` with a `HelloRetryRequest` carrying a
//! cookie: an HMAC over the client's address and the hash of that `ClientHello`. The server
//! keeps nothing in the meantime; the cookie carries what it needs to resume (RFC 9147,
//! Section 5.1). A client that cannot receive at its claimed address never gets further, so the
//! server cannot be used to flood a third party with its certificate.

cfg_select! {
    feature = "x25519" => {
        use embassy_crypto::x25519::{PublicKey, SecretKey};
        /// The key exchange group this build of the server uses.
        const GROUP: u16 = 0x001d;
    }
    feature = "key-share-p384" => {
        use embassy_crypto::p384::{PublicKey, SecretKey};
        const GROUP: u16 = 0x0018;
    }
    _ => {
        use embassy_crypto::p256::{PublicKey, SecretKey};
        const GROUP: u16 = 0x0017;
    }
}

use super::handshake::{
    DTLS12, DTLS13, EXTENSION_COOKIE, EXTENSION_KEY_SHARE, EXTENSION_SUPPORTED_VERSIONS,
    FragmentOutcome, HANDSHAKE_HEADER_LEN, HELLO_RETRY_REQUEST_RANDOM, TLS_HANDSHAKE_HEADER_LEN,
};
use super::*;
use crate::crypto::{ByteArray, TlsHmac};
use crate::key_schedule::HashOutput;

const HANDSHAKE_CLIENT_HELLO: u8 = 1;
const HANDSHAKE_FINISHED: u8 = 20;
const EXTENSION_SUPPORTED_GROUPS: u16 = 10;
const EXTENSION_SIGNATURE_ALGORITHMS: u16 = 13;
/// The `HelloRetryRequest` also asked for a key share in our group.
const COOKIE_FLAG_GROUP: u8 = 1;

/// What a DTLS server needs to accept a connection.
#[derive(Clone, Copy)]
pub struct DtlsServerContext<'a> {
    certificates: &'a [Certificate<&'a [u8]>],
    private_key: &'a PrivateKey,
    cookie_secret: &'a [u8; 32],
    peer: &'a [u8],
    require_cookie: bool,
}

impl<'a> DtlsServerContext<'a> {
    /// - `certificates`: the server's certificate first, then any intermediates.
    /// - `private_key`: the key of the first certificate.
    /// - `cookie_secret`: random bytes that key the cookies. Keep one secret for all
    ///   connections, and replace it now and then; a cookie made with an old secret no longer
    ///   verifies.
    /// - `peer`: the client's address, in any stable encoding (such as the IP address and port
    ///   bytes). Cookies are bound to it.
    pub fn new(
        certificates: &'a [Certificate<&'a [u8]>],
        private_key: &'a PrivateKey,
        cookie_secret: &'a [u8; 32],
        peer: &'a [u8],
    ) -> Self {
        Self {
            certificates,
            private_key,
            cookie_secret,
            peer,
            require_cookie: true,
        }
    }

    /// Skip the cookie exchange when the client's first `ClientHello` is acceptable. This saves
    /// a round trip, but the server then answers any address with its whole first flight. Only
    /// for networks where addresses cannot be spoofed.
    pub fn without_cookie(mut self) -> Self {
        self.require_cookie = false;
        self
    }
}

/// The parts of a `ClientHello` the server acts on.
struct ClientHelloInfo<'m> {
    session_id: &'m [u8],
    offers_suite: bool,
    offers_dtls13: bool,
    signature_ok: bool,
    supports_group: bool,
    key_share: Option<&'m [u8]>,
    cookie: Option<&'m [u8]>,
}

/// A bounds-checked reader over a message body.
struct Reader<'m>(&'m [u8]);

impl<'m> Reader<'m> {
    fn take(&mut self, n: usize) -> Result<&'m [u8], TlsError> {
        if n > self.0.len() {
            return Err(decode_error());
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, TlsError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, TlsError> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn vec8(&mut self) -> Result<&'m [u8], TlsError> {
        let n = usize::from(self.u8()?);
        self.take(n)
    }

    fn vec16(&mut self) -> Result<&'m [u8], TlsError> {
        let n = usize::from(self.u16()?);
        self.take(n)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

fn contains_u16(list: &[u8], value: u16) -> bool {
    list.chunks_exact(2)
        .any(|c| u16::from_be_bytes([c[0], c[1]]) == value)
}

fn parse_client_hello<CipherSuite: TlsCipherSuite>(
    body: &[u8],
    scheme: u16,
) -> Result<ClientHelloInfo<'_>, TlsError> {
    let mut r = Reader(body);
    let legacy_version = r.u16()?;
    r.take(32)?;
    let session_id = r.vec8()?;
    let legacy_cookie = r.vec8()?;
    let suites = r.vec16()?;
    let compression = r.vec8()?;
    if legacy_version != DTLS12 || !legacy_cookie.is_empty() || !compression.contains(&0) {
        // A DTLS 1.2 client, or a malformed hello.
        return Err(TlsError::AbortHandshake(
            AlertLevel::Fatal,
            AlertDescription::ProtocolVersion,
        ));
    }
    let mut info = ClientHelloInfo {
        session_id,
        offers_suite: contains_u16(suites, CipherSuite::CODE_POINT),
        offers_dtls13: false,
        signature_ok: false,
        supports_group: false,
        key_share: None,
        cookie: None,
    };
    let mut extensions = Reader(r.vec16()?);
    if !r.is_empty() {
        return Err(decode_error());
    }
    while !extensions.is_empty() {
        let kind = extensions.u16()?;
        let mut data = Reader(extensions.vec16()?);
        match kind {
            EXTENSION_SUPPORTED_VERSIONS => info.offers_dtls13 = contains_u16(data.vec8()?, DTLS13),
            EXTENSION_SIGNATURE_ALGORITHMS => {
                info.signature_ok = contains_u16(data.vec16()?, scheme)
            }
            EXTENSION_SUPPORTED_GROUPS => info.supports_group = contains_u16(data.vec16()?, GROUP),
            EXTENSION_COOKIE => info.cookie = Some(data.vec16()?),
            EXTENSION_KEY_SHARE => {
                let mut shares = Reader(data.vec16()?);
                while !shares.is_empty() {
                    let group = shares.u16()?;
                    let key = shares.vec16()?;
                    if group == GROUP && info.key_share.is_none() {
                        info.key_share = Some(key);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(info)
}

/// The cookie's MAC: over the flags, the client's address and the hash of its first hello.
fn cookie_tag<H: TlsHash>(secret: &[u8; 32], flags: u8, peer: &[u8], hello_hash: &[u8]) -> H::Hmac {
    let mut mac = <H::Hmac as TlsHmac>::new(secret);
    mac.update(b"embedded-tls dtls13 cookie");
    mac.update(&[flags]);
    mac.update(&(peer.len() as u16).to_be_bytes());
    mac.update(peer);
    mac.update(hello_hash);
    mac
}

/// Write a `HelloRetryRequest` body. It is a function of its inputs only, so that the server
/// can rebuild it for the transcript when the cookie comes back.
fn encode_hello_retry<CipherSuite: TlsCipherSuite>(
    buf: &mut CryptoBuffer<'_>,
    session_id: &[u8],
    cookie: &[u8],
    flags: u8,
) -> Result<(), TlsError> {
    buf.push(HANDSHAKE_SERVER_HELLO)?;
    buf.with_u24_length(|buf| {
        buf.push_u16(DTLS12)?;
        buf.extend_from_slice(&HELLO_RETRY_REQUEST_RANDOM)?;
        buf.with_u8_length(|buf| buf.extend_from_slice(session_id))?;
        buf.push_u16(CipherSuite::CODE_POINT)?;
        buf.push(0)?;
        buf.with_u16_length(|buf| {
            buf.push_u16(EXTENSION_SUPPORTED_VERSIONS)?;
            buf.push_u16(2)?;
            buf.push_u16(DTLS13)?;
            if flags & COOKIE_FLAG_GROUP != 0 {
                buf.push_u16(EXTENSION_KEY_SHARE)?;
                buf.push_u16(2)?;
                buf.push_u16(GROUP)?;
            }
            buf.push_u16(EXTENSION_COOKIE)?;
            buf.with_u16_length(|buf| buf.with_u16_length(|buf| buf.extend_from_slice(cookie)))
        })
    })
}

fn encode_server_hello<CipherSuite: TlsCipherSuite>(
    buf: &mut CryptoBuffer<'_>,
    session_id: &[u8],
    public_key: &[u8],
) -> Result<(), TlsError> {
    let mut random = [0u8; 32];
    embassy_crypto::rng_fill_bytes(&mut random);
    buf.push(HANDSHAKE_SERVER_HELLO)?;
    buf.with_u24_length(|buf| {
        buf.push_u16(DTLS12)?;
        buf.extend_from_slice(&random)?;
        buf.with_u8_length(|buf| buf.extend_from_slice(session_id))?;
        buf.push_u16(CipherSuite::CODE_POINT)?;
        buf.push(0)?;
        buf.with_u16_length(|buf| {
            buf.push_u16(EXTENSION_SUPPORTED_VERSIONS)?;
            buf.push_u16(2)?;
            buf.push_u16(DTLS13)?;
            buf.push_u16(EXTENSION_KEY_SHARE)?;
            buf.with_u16_length(|buf| {
                buf.push_u16(GROUP)?;
                buf.with_u16_length(|buf| buf.extend_from_slice(public_key))
            })
        })
    })
}

fn handshake_failure() -> TlsError {
    TlsError::AbortHandshake(AlertLevel::Fatal, AlertDescription::HandshakeFailure)
}

/// What to do with a `ClientHello`.
enum Decision<CipherSuite: TlsCipherSuite> {
    /// Ask again, with a cookie and these flags.
    Retry { flags: u8 },
    /// Go on. `first_hello` is the hash of the first `ClientHello` and the flags of our
    /// `HelloRetryRequest`, when there was one.
    Proceed {
        first_hello: Option<(HashOutput<CipherSuite>, u8)>,
    },
    /// Ignore it: a cookie that does not verify.
    Drop,
}

/// The server's state while the handshake runs.
struct ServerHandshake<CipherSuite: DtlsCipherSuite> {
    transcript: CipherSuite::Hash,
    key_schedule: KeySchedule<CipherSuite>,
}

impl<CipherSuite: DtlsCipherSuite> HandshakeRole<CipherSuite> for ServerHandshake<CipherSuite> {
    fn on_message(
        &mut self,
        engine: &mut Engine<CipherSuite>,
        message: &[u8],
        epoch: u64,
        _tx: &mut [u8],
        out: &mut Outcome,
    ) -> Result<(), TlsError> {
        if engine.phase != Phase::WaitClientFlight || epoch != 2 || message[0] != HANDSHAKE_FINISHED
        {
            // We never ask for a client certificate, so `Finished` is all that comes.
            return Err(unexpected_message());
        }
        let hash = self.transcript.clone().finalize();
        if !key_schedule::verify_finished::<CipherSuite>(
            &self.key_schedule.client_handshake,
            &hash,
            &message[TLS_HANDSHAKE_HEADER_LEN..],
        )? {
            warn!("DTLS: client Finished does not verify");
            return Err(TlsError::AbortHandshake(
                AlertLevel::Fatal,
                AlertDescription::DecryptError,
            ));
        }
        self.transcript.update(message);
        engine.read_application = Some(Epoch::new(3, &self.key_schedule.client_application)?);
        // The client's Finished acknowledges our flight. Its handshake keys stay, so that a
        // retransmitted Finished (our ACK was lost) still decrypts and is acknowledged again.
        engine.flight.active = false;
        engine.flight.end = 0;
        engine.flight.messages.clear();
        engine.flight.records.clear();
        engine.write_handshake = None;
        engine.phase = Phase::Connected;
        out.send_ack = true;
        debug!("DTLS handshake complete");
        Ok(())
    }
}

impl<Socket, CipherSuite> DtlsConnection<'_, Socket, CipherSuite>
where
    Socket: DatagramSocket,
    CipherSuite: DtlsCipherSuite,
{
    /// Run the handshake as the server. Returns once the client's `Finished` has been
    /// verified; the connection then sends and receives like a client connection.
    ///
    /// `socket` must deliver this client's datagrams only: route datagrams by the sender's
    /// address before this connection sees them, and pass that address in `context`.
    /// Datagrams that are not an acceptable `ClientHello` are ignored until one arrives. If the
    /// socket times out before then, `accept` returns [`TlsError::Io`] with
    /// [`embedded_io::ErrorKind::TimedOut`] and can be called again.
    pub async fn accept(&mut self, context: DtlsServerContext<'_>) -> Result<(), TlsError> {
        if self.engine.phase != Phase::Idle {
            return Err(TlsError::InternalError);
        }
        if context.certificates.is_empty() {
            return Err(TlsError::InvalidCertificate);
        }
        self.engine.role = Role::Server;
        self.engine.phase = Phase::WaitClientHello;
        let result = self.accept_inner(&context).await;
        if matches!(result, Err(TlsError::Io(ErrorKind::TimedOut)))
            && self.engine.phase == Phase::WaitClientHello
        {
            // No client yet; the cookie keeps nothing, so starting over loses nothing.
            self.engine.phase = Phase::Idle;
            return result;
        }
        if let Err(e) = result {
            if let TlsError::AbortHandshake(level, description) = e {
                let _ = self.send_alert(level, description).await;
            }
            self.engine.phase = Phase::Closed;
        }
        result
    }

    async fn accept_inner(&mut self, context: &DtlsServerContext<'_>) -> Result<(), TlsError> {
        let (hello_len, record_seq, msg_seq, first_hello) = self.wait_client_hello(context).await?;

        // The transcript: the first hello's hash and our HelloRetryRequest when there was one,
        // then this hello.
        let mut hs = ServerHandshake::<CipherSuite> {
            transcript: CipherSuite::Hash::new(),
            key_schedule: KeySchedule::new(),
        };
        let scheme = context.private_key.signature_scheme().as_u16();
        let hello = &self.handshake_buf[..hello_len];
        let info = parse_client_hello::<CipherSuite>(&hello[TLS_HANDSHAKE_HEADER_LEN..], scheme)?;
        if let Some((hash, flags)) = &first_hello {
            hs.transcript
                .update(&[HANDSHAKE_MESSAGE_HASH, 0, 0, hash.as_ref().len() as u8]);
            hs.transcript.update(hash.as_ref());
            let cookie = info.cookie.ok_or(TlsError::InternalError)?;
            let mut buf = CryptoBuffer::wrap(&mut self.tx[..]);
            encode_hello_retry::<CipherSuite>(&mut buf, info.session_id, cookie, *flags)?;
            hs.transcript.update(buf.as_slice());
        }
        hs.transcript.update(hello);

        let client_key = info.key_share.ok_or_else(handshake_failure)?;
        let secret = SecretKey::generate().map_err(|_| TlsError::CryptoError)?;
        cfg_select! {
            feature = "x25519" => {
                let client_key = PublicKey::from_bytes(
                    client_key.try_into().map_err(|_| TlsError::InvalidKeyShare)?,
                );
                let public_key = secret.public_key().map_err(|_| TlsError::CryptoError)?.to_bytes();
            }
            _ => {
                let client_key = PublicKey::from_sec1(
                    client_key.try_into().map_err(|_| TlsError::InvalidKeyShare)?,
                )
                .map_err(|_| TlsError::InvalidKeyShare)?;
                let public_key = secret.public_key().map_err(|_| TlsError::CryptoError)?.to_sec1();
            }
        }
        let shared = secret
            .diffie_hellman(&client_key)
            .map_err(|_| TlsError::InvalidKeyShare)?;

        // The session ID is echoed; copy it out of the handshake buffer first.
        let mut session_id: Vec<u8, 32> = Vec::new();
        session_id
            .extend_from_slice(info.session_id)
            .map_err(|_| decode_error())?;

        // Our next messages, and the client's.
        self.engine.next_send_seq = if first_hello.is_some() { 1 } else { 0 };
        self.engine.plaintext_seq = record_seq;
        self.engine.reassembler.expect(msg_seq.wrapping_add(1));

        let engine = &mut self.engine;
        let tx = &mut *self.tx;
        engine.flight_begin(Protection::Plaintext);
        engine.flight_push(tx, Some(&mut hs.transcript), |buf| {
            encode_server_hello::<CipherSuite>(buf, &session_id, public_key.as_ref())
        })?;
        hs.key_schedule
            .handshake(shared.as_bytes(), &hs.transcript)?;
        engine.write_handshake = Some(Epoch::new(2, &hs.key_schedule.server_handshake)?);
        engine.read_handshake = Some(Epoch::new(2, &hs.key_schedule.client_handshake)?);

        engine.flight.protection = Protection::Handshake;
        // EncryptedExtensions: nothing to say.
        engine.flight_push(tx, Some(&mut hs.transcript), |buf| {
            buf.extend_from_slice(&[8, 0, 0, 2, 0, 0])
        })?;
        let mut certificate = CertificateRef::with_context(&[]);
        for cert in context.certificates {
            certificate.add(cert.into())?;
        }
        // A client's Certificate and the server's share one format.
        engine.flight_push(tx, Some(&mut hs.transcript), |buf| {
            ClientHandshake::<CipherSuite>::ClientCert(certificate).encode(buf)
        })?;
        let message = certificate_verify_message(
            b"TLS 1.3, server CertificateVerify\x00",
            hs.transcript.clone().finalize().as_ref(),
        )?;
        let mut signature = Vec::new();
        context.private_key.sign(&message, &mut signature)?;
        let verify = CertificateVerify {
            signature_scheme: context.private_key.signature_scheme(),
            signature,
        };
        engine.flight_push(tx, Some(&mut hs.transcript), |buf| {
            ClientHandshake::<CipherSuite>::ClientCertVerify(verify).encode(buf)
        })?;
        let finished = key_schedule::finished_verify_data::<CipherSuite>(
            &hs.key_schedule.server_handshake,
            &hs.transcript,
        )?;
        engine.flight_push(tx, Some(&mut hs.transcript), |buf| {
            ClientHandshake::<CipherSuite>::Finished(Finished {
                verify: finished,
                hash: None,
            })
            .encode(buf)
        })?;
        hs.key_schedule.application(&hs.transcript)?;
        engine.write_application = Some(Epoch::new(3, &hs.key_schedule.server_application)?);
        engine.phase = Phase::WaitClientFlight;

        self.handshake(&mut hs).await
    }

    /// Wait for an acceptable `ClientHello`, answering the others with a `HelloRetryRequest`.
    /// It is left in TLS format at the start of the handshake buffer. Returns its length, its
    /// record and message sequence numbers, and what the cookie carried.
    #[allow(clippy::type_complexity)]
    async fn wait_client_hello(
        &mut self,
        context: &DtlsServerContext<'_>,
    ) -> Result<(usize, u64, u16, Option<(HashOutput<CipherSuite>, u8)>), TlsError> {
        let scheme = context.private_key.signature_scheme().as_u16();
        loop {
            let len = self
                .socket
                .recv(self.rx)
                .await
                .map_err(|e| TlsError::Io(e.kind()))?;
            let mut pos = 0;
            while let Some((raw, next)) = record::next_record(&self.rx[..len], pos) {
                pos = next;
                let RawRecord::Plaintext {
                    content_type: ContentType::Handshake,
                    epoch: 0,
                    seq,
                    start,
                    end,
                } = raw
                else {
                    continue;
                };
                let mut fragment_pos = 0;
                let Ok(Some(fragment)) =
                    handshake::next_fragment(&self.rx[start..end], &mut fragment_pos)
                else {
                    continue;
                };
                if fragment.msg_type != HANDSHAKE_CLIENT_HELLO {
                    continue;
                }
                // A ClientHello carrying a cookie can be too large for one datagram, so
                // fragments are reassembled. Only the handshake buffer holds them, and a
                // fragment of another ClientHello starts over.
                let msg_seq = fragment.msg_seq;
                let reassembler = &mut self.engine.reassembler;
                if reassembler.next_seq() != msg_seq {
                    reassembler.expect(msg_seq);
                }
                let mut outcome = reassembler.add(&fragment, 0, self.handshake_buf);
                if matches!(outcome, Ok(FragmentOutcome::Dropped)) {
                    reassembler.expect(msg_seq);
                    outcome = reassembler.add(&fragment, 0, self.handshake_buf);
                }
                if !matches!(outcome, Ok(FragmentOutcome::Accepted)) {
                    continue;
                }
                let Some((hello_len, _)) = reassembler.complete() else {
                    continue;
                };
                reassembler.expect(msg_seq.wrapping_add(1));

                let hello = &self.handshake_buf[..hello_len];
                let decision = Self::decide(context, scheme, hello)?;
                match decision {
                    Decision::Drop => continue,
                    Decision::Proceed { first_hello } => {
                        return Ok((hello_len, seq, msg_seq, first_hello));
                    }
                    Decision::Retry { flags } => {
                        self.send_hello_retry(context, hello_len, seq, msg_seq, flags)
                            .await?;
                    }
                }
            }
        }
    }

    fn decide(
        context: &DtlsServerContext<'_>,
        scheme: u16,
        hello: &[u8],
    ) -> Result<Decision<CipherSuite>, TlsError> {
        let info = parse_client_hello::<CipherSuite>(&hello[TLS_HANDSHAKE_HEADER_LEN..], scheme)?;
        if !info.offers_dtls13 {
            return Err(TlsError::AbortHandshake(
                AlertLevel::Fatal,
                AlertDescription::ProtocolVersion,
            ));
        }
        if !info.offers_suite || !info.signature_ok {
            return Err(handshake_failure());
        }

        let first_hello = match info.cookie {
            None => None,
            Some(cookie) => {
                let hash_len = HashOutput::<CipherSuite>::zeroed().as_ref().len();
                if cookie.len() != 1 + 2 * hash_len {
                    return Ok(Decision::Drop);
                }
                let flags = cookie[0];
                let hash = &cookie[1..1 + hash_len];
                let tag = &cookie[1 + hash_len..];
                if !cookie_tag::<CipherSuite::Hash>(
                    context.cookie_secret,
                    flags,
                    context.peer,
                    hash,
                )
                .verify(tag)
                {
                    debug!("DTLS: dropping a ClientHello with a cookie that does not verify");
                    return Ok(Decision::Drop);
                }
                let mut output = HashOutput::<CipherSuite>::zeroed();
                output.as_mut().copy_from_slice(hash);
                Some((output, flags))
            }
        };

        let retried_for_group = first_hello
            .as_ref()
            .is_some_and(|(_, flags)| flags & COOKIE_FLAG_GROUP != 0);
        if info.key_share.is_none() {
            if info.supports_group && !retried_for_group {
                // Ask for a key share in our group; the cookie remembers that we did.
                return Ok(match first_hello {
                    Some(_) => Decision::Drop,
                    None => Decision::Retry {
                        flags: COOKIE_FLAG_GROUP,
                    },
                });
            }
            return Err(handshake_failure());
        }
        if first_hello.is_none() && context.require_cookie {
            return Ok(Decision::Retry { flags: 0 });
        }
        Ok(Decision::Proceed { first_hello })
    }

    /// Answer a `ClientHello` with a `HelloRetryRequest` carrying a cookie. Nothing is kept.
    async fn send_hello_retry(
        &mut self,
        context: &DtlsServerContext<'_>,
        hello_len: usize,
        record_seq: u64,
        msg_seq: u16,
        flags: u8,
    ) -> Result<(), TlsError> {
        let hash = CipherSuite::Hash::digest(&self.handshake_buf[..hello_len]);
        let tag = cookie_tag::<CipherSuite::Hash>(
            context.cookie_secret,
            flags,
            context.peer,
            hash.as_ref(),
        )
        .finalize();
        let mut cookie: Vec<u8, { 1 + 2 * 64 }> = Vec::new();
        cookie.push(flags).map_err(|_| TlsError::InternalError)?;
        cookie
            .extend_from_slice(hash.as_ref())
            .map_err(|_| TlsError::InternalError)?;
        cookie
            .extend_from_slice(tag.as_ref())
            .map_err(|_| TlsError::InternalError)?;

        let scheme = context.private_key.signature_scheme().as_u16();
        let info = parse_client_hello::<CipherSuite>(
            &self.handshake_buf[TLS_HANDSHAKE_HEADER_LEN..hello_len],
            scheme,
        )?;

        // A plaintext record holding one unfragmented handshake message.
        let content_start = PLAINTEXT_HEADER_LEN + HANDSHAKE_HEADER_LEN - TLS_HANDSHAKE_HEADER_LEN;
        let mut buf = CryptoBuffer::wrap(&mut self.tx[content_start..]);
        encode_hello_retry::<CipherSuite>(&mut buf, info.session_id, &cookie, flags)?;
        let message_len = buf.len();
        let body_len = message_len - TLS_HANDSHAKE_HEADER_LEN;
        let content_len = HANDSHAKE_HEADER_LEN + body_len;
        // Move the body after the 12-byte DTLS header.
        self.tx.copy_within(
            content_start + TLS_HANDSHAKE_HEADER_LEN..content_start + message_len,
            PLAINTEXT_HEADER_LEN + HANDSHAKE_HEADER_LEN,
        );
        // The server's first message, numbered 0, whatever the client's number.
        let _ = msg_seq;
        handshake::write_fragment_header(
            &mut self.tx[PLAINTEXT_HEADER_LEN..],
            HANDSHAKE_SERVER_HELLO,
            body_len,
            0,
            0,
            body_len,
        );
        // RFC 9147, Section 5.1: the HelloRetryRequest takes the ClientHello's record number.
        record::write_plaintext_header(self.tx, ContentType::Handshake, record_seq, content_len)?;
        debug!("DTLS: sending a HelloRetryRequest with a cookie");
        self.socket
            .send(&self.tx[..PLAINTEXT_HEADER_LEN + content_len])
            .await
            .map_err(|e| TlsError::Io(e.kind()))
    }
}
