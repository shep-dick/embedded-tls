//! DTLS 1.3 handshake framing (RFC 9147, Section 5).
//!
//! On the wire, each handshake message carries a 12-byte header with a message sequence number
//! and a fragment offset and length. The transcript hash, however, covers the messages with the
//! 4-byte TLS 1.3 header, as if they had never been fragmented (RFC 9147, Section 5.2). This
//! module therefore keeps complete messages in the TLS 1.3 format and converts at the edges.

use heapless::Vec;

use crate::TlsError;
use crate::alert::{AlertDescription, AlertLevel};
use crate::buffer::CryptoBuffer;
use crate::config::TlsCipherSuite;
use crate::extensions::extension_data::alpn::AlpnProtocolNameList;
use crate::extensions::extension_data::server_name::ServerNameList;
use crate::extensions::extension_data::signature_algorithms::SignatureAlgorithms;
use crate::extensions::extension_data::supported_groups::SupportedGroups;
use crate::extensions::messages::ClientHelloExtension;
use crate::handshake::client_hello::ClientHello;
use crate::handshake::server_hello::ServerHello;
use crate::parse_buffer::ParseBuffer;

/// Size of the DTLS handshake message header.
pub(crate) const HANDSHAKE_HEADER_LEN: usize = 12;

/// Size of the TLS 1.3 handshake message header the transcript uses.
pub(crate) const TLS_HANDSHAKE_HEADER_LEN: usize = 4;

/// `ProtocolVersion` of DTLS 1.2, the legacy version of DTLS 1.3 messages.
pub(crate) const DTLS12: u16 = 0xfefd;

/// `ProtocolVersion` of DTLS 1.3, as sent in `supported_versions`.
pub(crate) const DTLS13: u16 = 0xfefc;

/// The `random` of a `HelloRetryRequest` (RFC 8446, Section 4.1.3).
pub(crate) const HELLO_RETRY_REQUEST_RANDOM: [u8; 32] = [
    0xCF, 0x21, 0xAD, 0x74, 0xE5, 0x9A, 0x61, 0x11, 0xBE, 0x1D, 0x8C, 0x02, 0x1E, 0x65, 0xB8, 0x91,
    0xC2, 0xA2, 0x11, 0x16, 0x7A, 0xBB, 0x8C, 0x5E, 0x07, 0x9E, 0x09, 0xE2, 0xC8, 0xA8, 0x33, 0x9C,
];

pub(crate) const EXTENSION_SUPPORTED_VERSIONS: u16 = 43;
pub(crate) const EXTENSION_COOKIE: u16 = 44;
pub(crate) const EXTENSION_KEY_SHARE: u16 = 51;

/// The longest cookie a `HelloRetryRequest` may carry for us to echo it.
pub(crate) const MAX_COOKIE_LEN: usize = 255;

pub(crate) const HANDSHAKE_SERVER_HELLO: u8 = 2;
pub(crate) const HANDSHAKE_NEW_SESSION_TICKET: u8 = 4;
pub(crate) const HANDSHAKE_KEY_UPDATE: u8 = 24;
pub(crate) const HANDSHAKE_MESSAGE_HASH: u8 = 254;

fn illegal_parameter() -> TlsError {
    TlsError::AbortHandshake(AlertLevel::Fatal, AlertDescription::IllegalParameter)
}

fn decode_error() -> TlsError {
    TlsError::AbortHandshake(AlertLevel::Fatal, AlertDescription::DecodeError)
}

/// One fragment of a handshake message, as received.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Fragment<'a> {
    pub(crate) msg_type: u8,
    pub(crate) length: usize,
    pub(crate) msg_seq: u16,
    pub(crate) offset: usize,
    pub(crate) data: &'a [u8],
}

/// Split the next fragment off a handshake record's content. Returns `Ok(None)` at its end.
pub(crate) fn next_fragment<'a>(
    content: &'a [u8],
    pos: &mut usize,
) -> Result<Option<Fragment<'a>>, TlsError> {
    let rest = &content[*pos..];
    if rest.is_empty() {
        return Ok(None);
    }
    if rest.len() < HANDSHAKE_HEADER_LEN {
        return Err(TlsError::InvalidHandshake);
    }
    let u24 = |b: &[u8]| (usize::from(b[0]) << 16) | (usize::from(b[1]) << 8) | usize::from(b[2]);
    let msg_type = rest[0];
    let length = u24(&rest[1..4]);
    let msg_seq = u16::from_be_bytes([rest[4], rest[5]]);
    let offset = u24(&rest[6..9]);
    let fragment_len = u24(&rest[9..12]);
    let end = HANDSHAKE_HEADER_LEN + fragment_len;
    if end > rest.len() || offset + fragment_len > length {
        return Err(TlsError::InvalidHandshake);
    }
    *pos += end;
    Ok(Some(Fragment {
        msg_type,
        length,
        msg_seq,
        offset,
        data: &rest[HANDSHAKE_HEADER_LEN..end],
    }))
}

/// Write the DTLS header of a fragment of a message of type `msg_type` and `length` bytes.
pub(crate) fn write_fragment_header(
    out: &mut [u8],
    msg_type: u8,
    length: usize,
    msg_seq: u16,
    offset: usize,
    fragment_len: usize,
) {
    let u24 = |v: usize| [(v >> 16) as u8, (v >> 8) as u8, v as u8];
    out[0] = msg_type;
    out[1..4].copy_from_slice(&u24(length));
    out[4..6].copy_from_slice(&msg_seq.to_be_bytes());
    out[6..9].copy_from_slice(&u24(offset));
    out[9..12].copy_from_slice(&u24(fragment_len));
}

/// What happened to a fragment given to the [`Reassembler`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FragmentOutcome {
    /// Part of the message we wait for. The message may now be complete.
    Accepted,
    /// Part of a message we already processed: the peer is retransmitting.
    Duplicate,
    /// Part of a later message, or inconsistent with what we have. It was not kept, so the
    /// record that carried it must not be acknowledged.
    Dropped,
}

struct Partial {
    msg_type: u8,
    length: usize,
    epoch: u64,
    /// Received byte ranges of the body, sorted and merged.
    ranges: Vec<(usize, usize), 8>,
}

/// Reassembles the peer's handshake messages, one at a time and in order.
///
/// The message being assembled is kept in TLS 1.3 format in a caller-provided buffer: a 4-byte
/// header, then the body. Fragments of later messages are not buffered; the peer retransmits
/// them, which keeps memory use bounded by the largest single message.
pub(crate) struct Reassembler {
    next_seq: u16,
    partial: Option<Partial>,
}

impl Reassembler {
    pub(crate) fn new() -> Self {
        Self {
            next_seq: 0,
            partial: None,
        }
    }

    /// Expect the peer's next message to carry `msg_seq`. A server uses this after reading a
    /// `ClientHello` outside the reassembler.
    pub(crate) fn expect(&mut self, msg_seq: u16) {
        self.partial = None;
        self.next_seq = msg_seq;
    }

    /// The message sequence number of the message being assembled.
    pub(crate) fn next_seq(&self) -> u16 {
        self.next_seq
    }

    /// Add a fragment that arrived in `epoch`. `buf` holds the message being assembled.
    pub(crate) fn add(
        &mut self,
        fragment: &Fragment<'_>,
        epoch: u64,
        buf: &mut [u8],
    ) -> Result<FragmentOutcome, TlsError> {
        if fragment.msg_seq < self.next_seq {
            return Ok(FragmentOutcome::Duplicate);
        }
        if fragment.msg_seq > self.next_seq {
            return Ok(FragmentOutcome::Dropped);
        }
        let partial = match &mut self.partial {
            Some(partial) => {
                if partial.msg_type != fragment.msg_type
                    || partial.length != fragment.length
                    || partial.epoch != epoch
                {
                    return Ok(FragmentOutcome::Dropped);
                }
                partial
            }
            None => {
                if TLS_HANDSHAKE_HEADER_LEN + fragment.length > buf.len() {
                    warn!(
                        "DTLS handshake message of {} bytes does not fit the handshake buffer",
                        fragment.length
                    );
                    return Err(TlsError::InsufficientSpace);
                }
                buf[0] = fragment.msg_type;
                buf[1..4].copy_from_slice(&(fragment.length as u32).to_be_bytes()[1..]);
                self.partial.insert(Partial {
                    msg_type: fragment.msg_type,
                    length: fragment.length,
                    epoch,
                    ranges: Vec::new(),
                })
            }
        };

        let start = fragment.offset;
        let end = start + fragment.data.len();
        buf[TLS_HANDSHAKE_HEADER_LEN + start..TLS_HANDSHAKE_HEADER_LEN + end]
            .copy_from_slice(fragment.data);
        if start < end && !insert_range(&mut partial.ranges, start, end) {
            // Too many gaps to track. Forget this fragment; it comes again.
            return Ok(FragmentOutcome::Dropped);
        }
        Ok(FragmentOutcome::Accepted)
    }

    /// The complete message, in TLS 1.3 format at the start of the buffer, and the epoch it
    /// arrived in, if the message being assembled is complete.
    pub(crate) fn complete(&self) -> Option<(usize, u64)> {
        let partial = self.partial.as_ref()?;
        let complete = partial.length == 0
            || (partial.ranges.len() == 1 && partial.ranges[0] == (0, partial.length));
        complete.then_some((TLS_HANDSHAKE_HEADER_LEN + partial.length, partial.epoch))
    }

    /// Move on to the next message.
    pub(crate) fn advance(&mut self) {
        self.partial = None;
        self.next_seq = self.next_seq.wrapping_add(1);
    }
}

/// Insert `[start, end)` into a sorted list of disjoint ranges, merging neighbours.
fn insert_range<const N: usize>(
    ranges: &mut Vec<(usize, usize), N>,
    start: usize,
    end: usize,
) -> bool {
    let mut start = start;
    let mut end = end;
    let mut i = 0;
    while i < ranges.len() {
        let (s, e) = ranges[i];
        if e < start {
            i += 1;
        } else if end < s {
            break;
        } else {
            start = start.min(s);
            end = end.max(e);
            ranges.remove(i);
        }
    }
    ranges.insert(i, (start, end)).is_ok()
}

/// Encode a DTLS 1.3 `ClientHello`, in TLS 1.3 format, to `buf` (RFC 9147, Section 5.3).
///
/// It reuses the key shares and the extensions of the TLS 1.3 `ClientHello`, with the DTLS
/// versions, the empty `legacy_cookie` field and, after a `HelloRetryRequest`, the `cookie`
/// extension.
pub(crate) fn encode_client_hello<CipherSuite: TlsCipherSuite>(
    hello: &ClientHello<'_, CipherSuite>,
    cookie: Option<&[u8]>,
    buf: &mut CryptoBuffer<'_>,
) -> Result<(), TlsError> {
    let config = hello.config;
    buf.push(1).map_err(|_| TlsError::EncodeError)?;
    buf.with_u24_length(|buf| {
        buf.push_u16(DTLS12)?;
        buf.extend_from_slice(hello.random())?;
        // legacy_session_id: empty, DTLS 1.3 has no middlebox compatibility mode.
        buf.push(0)?;
        // legacy_cookie: empty (RFC 9147, Section 5.3).
        buf.push(0)?;
        buf.push_u16(2)?;
        buf.push_u16(CipherSuite::CODE_POINT)?;
        buf.push(1)?;
        buf.push(0)?;

        buf.with_u16_length(|buf| {
            // supported_versions: DTLS 1.3 only.
            buf.push_u16(EXTENSION_SUPPORTED_VERSIONS)?;
            buf.push_u16(3)?;
            buf.push(2)?;
            buf.push_u16(DTLS13)?;

            if !config.signature_schemes.is_empty() {
                ClientHelloExtension::SignatureAlgorithms(SignatureAlgorithms {
                    supported_signature_algorithms: config.signature_schemes.clone(),
                })
                .encode(buf)?;
            }

            if let Some(max_fragment_length) = config.max_fragment_length {
                ClientHelloExtension::MaxFragmentLength(max_fragment_length).encode(buf)?;
            }

            ClientHelloExtension::SupportedGroups(SupportedGroups {
                supported_groups: config.named_groups.clone(),
            })
            .encode(buf)?;

            hello.encode_key_share(buf)?;

            let host_name = config
                .server_name
                .filter(|name| !crate::handshake::client_hello::is_ip_address(name));
            if let Some(server_name) = host_name {
                ClientHelloExtension::ServerName(ServerNameList::single(server_name))
                    .encode(buf)?;
            }

            if let Some(alpn_protocols) = config.alpn_protocols {
                let mut protocols = Vec::new();
                for p in alpn_protocols {
                    protocols.push(*p).map_err(|_| TlsError::OutOfMemory)?;
                }
                ClientHelloExtension::ApplicationLayerProtocolNegotiation(AlpnProtocolNameList {
                    protocols,
                })
                .encode(buf)?;
            }

            if let Some(cookie) = cookie {
                buf.push_u16(EXTENSION_COOKIE)?;
                buf.with_u16_length(|buf| {
                    buf.with_u16_length(|buf| buf.extend_from_slice(cookie))
                })?;
            }
            Ok(())
        })
    })
}

/// A `ServerHello`, or a `HelloRetryRequest` asking for a second `ClientHello`.
pub(crate) enum ServerHelloKind<'a> {
    Hello(ServerHello<'a>),
    Retry {
        cookie: Option<&'a [u8]>,
        selected_group: Option<u16>,
    },
}

/// Parse and check the body of a `ServerHello` (RFC 9147, Section 5.4): the legacy version, the
/// empty session ID, the cipher suite we offered and DTLS 1.3 in `supported_versions`.
pub(crate) fn parse_server_hello<CipherSuite: TlsCipherSuite>(
    body: &[u8],
) -> Result<ServerHelloKind<'_>, TlsError> {
    let mut buf = ParseBuffer::new(body);
    let version = buf.read_u16().map_err(|_| decode_error())?;
    let mut random = [0u8; 32];
    buf.fill(&mut random).map_err(|_| decode_error())?;
    let session_id_len = buf.read_u8().map_err(|_| decode_error())?;
    buf.slice(usize::from(session_id_len))
        .map_err(|_| decode_error())?;
    let cipher_suite = buf.read_u16().map_err(|_| decode_error())?;
    let compression = buf.read_u8().map_err(|_| decode_error())?;
    if version != DTLS12
        || session_id_len != 0
        || cipher_suite != CipherSuite::CODE_POINT
        || compression != 0
    {
        warn!(
            "DTLS ServerHello refused: version {:x}, cipher suite {:x}",
            version, cipher_suite
        );
        return Err(illegal_parameter());
    }

    let extensions_len = buf.read_u16().map_err(|_| decode_error())?;
    let mut extensions = buf
        .slice(usize::from(extensions_len))
        .map_err(|_| decode_error())?;
    if !buf.is_empty() {
        return Err(decode_error());
    }

    let mut selected_version = None;
    let mut cookie = None;
    let mut selected_group = None;
    while !extensions.is_empty() {
        let extension_type = extensions.read_u16().map_err(|_| decode_error())?;
        let len = extensions.read_u16().map_err(|_| decode_error())?;
        let mut data = extensions
            .slice(usize::from(len))
            .map_err(|_| decode_error())?;
        match extension_type {
            EXTENSION_SUPPORTED_VERSIONS => {
                selected_version = Some(data.read_u16().map_err(|_| decode_error())?);
            }
            EXTENSION_COOKIE => {
                let cookie_len = data.read_u16().map_err(|_| decode_error())?;
                let value = data
                    .slice(usize::from(cookie_len))
                    .map_err(|_| decode_error())?;
                cookie = Some(value.as_slice());
            }
            EXTENSION_KEY_SHARE if random == HELLO_RETRY_REQUEST_RANDOM => {
                selected_group = Some(data.read_u16().map_err(|_| decode_error())?);
            }
            _ => {}
        }
    }
    if selected_version != Some(DTLS13) {
        warn!("DTLS ServerHello without DTLS 1.3 in supported_versions");
        return Err(illegal_parameter());
    }

    if random == HELLO_RETRY_REQUEST_RANDOM {
        Ok(ServerHelloKind::Retry {
            cookie,
            selected_group,
        })
    } else {
        if cookie.is_some() {
            return Err(illegal_parameter());
        }
        Ok(ServerHelloKind::Hello(ServerHello::parse(
            &mut ParseBuffer::new(body),
        )?))
    }
}

/// A record number, as `ACK` messages list them (RFC 9147, Section 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecordNumber {
    pub(crate) epoch: u64,
    pub(crate) seq: u64,
}

/// Encode the content of an `ACK` record listing `records`.
pub(crate) fn encode_ack(records: &[RecordNumber], out: &mut [u8]) -> Result<usize, TlsError> {
    let len = records.len() * 16;
    if out.len() < 2 + len || len > usize::from(u16::MAX) {
        return Err(TlsError::InsufficientSpace);
    }
    out[..2].copy_from_slice(&(len as u16).to_be_bytes());
    for (i, record) in records.iter().enumerate() {
        let at = 2 + i * 16;
        out[at..at + 8].copy_from_slice(&record.epoch.to_be_bytes());
        out[at + 8..at + 16].copy_from_slice(&record.seq.to_be_bytes());
    }
    Ok(2 + len)
}

/// Parse the content of an `ACK` record, calling `f` for each record number.
pub(crate) fn parse_ack(content: &[u8], mut f: impl FnMut(RecordNumber)) -> Result<(), TlsError> {
    let mut buf = ParseBuffer::new(content);
    let len = usize::from(buf.read_u16().map_err(|_| TlsError::InvalidRecord)?);
    if len % 16 != 0 || buf.remaining() != len {
        return Err(TlsError::InvalidRecord);
    }
    for chunk in content[2..].chunks_exact(16) {
        f(RecordNumber {
            epoch: u64::from_be_bytes(unwrap!(chunk[..8].try_into().ok())),
            seq: u64::from_be_bytes(unwrap!(chunk[8..].try_into().ok())),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fragment(seq: u16, length: usize, offset: usize, data: &[u8]) -> Fragment<'_> {
        Fragment {
            msg_type: 11,
            length,
            msg_seq: seq,
            offset,
            data,
        }
    }

    #[test]
    fn fragments_round_trip_through_the_header() {
        let mut record = [0u8; 20];
        write_fragment_header(&mut record, 8, 100, 3, 40, 8);
        record[12..].copy_from_slice(b"abcdefgh");
        let mut pos = 0;
        let parsed = next_fragment(&record, &mut pos).unwrap().unwrap();
        assert_eq!(
            parsed,
            Fragment {
                msg_type: 8,
                length: 100,
                msg_seq: 3,
                offset: 40,
                data: b"abcdefgh"
            }
        );
        assert_eq!(next_fragment(&record, &mut pos).unwrap(), None);
    }

    #[test]
    fn a_fragment_past_the_message_end_is_refused() {
        let mut record = [0u8; 20];
        write_fragment_header(&mut record, 8, 10, 3, 4, 8);
        let mut pos = 0;
        assert!(next_fragment(&record, &mut pos).is_err());
    }

    #[test]
    fn out_of_order_fragments_reassemble() {
        let mut reassembler = Reassembler::new();
        let mut buf = [0u8; 64];
        let body = b"0123456789";
        assert_eq!(
            reassembler
                .add(&fragment(0, 10, 6, &body[6..]), 2, &mut buf)
                .unwrap(),
            FragmentOutcome::Accepted
        );
        assert_eq!(reassembler.complete(), None);
        reassembler
            .add(&fragment(0, 10, 0, &body[..3]), 2, &mut buf)
            .unwrap();
        assert_eq!(reassembler.complete(), None);
        // Overlapping retransmission.
        reassembler
            .add(&fragment(0, 10, 2, &body[2..7]), 2, &mut buf)
            .unwrap();
        assert_eq!(reassembler.complete(), Some((14, 2)));
        assert_eq!(&buf[..4], &[11, 0, 0, 10]);
        assert_eq!(&buf[4..14], body);
        reassembler.advance();

        assert_eq!(
            reassembler
                .add(&fragment(0, 10, 0, body), 2, &mut buf)
                .unwrap(),
            FragmentOutcome::Duplicate
        );
        assert_eq!(
            reassembler
                .add(&fragment(2, 10, 0, body), 2, &mut buf)
                .unwrap(),
            FragmentOutcome::Dropped
        );
    }

    #[test]
    fn a_fragment_from_another_epoch_is_not_mixed_in() {
        let mut reassembler = Reassembler::new();
        let mut buf = [0u8; 64];
        reassembler
            .add(&fragment(0, 10, 0, b"01234"), 0, &mut buf)
            .unwrap();
        assert_eq!(
            reassembler
                .add(&fragment(0, 10, 5, b"56789"), 2, &mut buf)
                .unwrap(),
            FragmentOutcome::Dropped
        );
    }

    #[test]
    fn a_message_larger_than_the_buffer_is_an_error() {
        let mut reassembler = Reassembler::new();
        let mut buf = [0u8; 8];
        assert!(
            reassembler
                .add(&fragment(0, 10, 0, b"01"), 0, &mut buf)
                .is_err()
        );
    }

    #[test]
    fn ranges_merge() {
        let mut ranges: Vec<(usize, usize), 4> = Vec::new();
        assert!(insert_range(&mut ranges, 10, 20));
        assert!(insert_range(&mut ranges, 30, 40));
        assert!(insert_range(&mut ranges, 0, 5));
        assert_eq!(&ranges[..], &[(0, 5), (10, 20), (30, 40)]);
        assert!(insert_range(&mut ranges, 5, 30));
        assert_eq!(&ranges[..], &[(0, 40)]);
    }

    #[test]
    fn ack_round_trip() {
        let records = [
            RecordNumber { epoch: 0, seq: 1 },
            RecordNumber { epoch: 2, seq: 7 },
        ];
        let mut out = [0u8; 64];
        let len = encode_ack(&records, &mut out).unwrap();
        assert_eq!(len, 34);
        let mut parsed = std::vec::Vec::new();
        parse_ack(&out[..len], |r| parsed.push(r)).unwrap();
        assert_eq!(parsed, records);
        assert!(parse_ack(&out[..len - 1], |_| {}).is_err());
    }
}
