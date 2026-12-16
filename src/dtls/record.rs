//! The DTLS 1.3 record layer (RFC 9147, Section 4).
//!
//! Epoch 0 records use the `DTLSPlaintext` header. Every later epoch uses the variable-length
//! unified header of `DTLSCiphertext`, with an AEAD-protected payload and an encrypted record
//! sequence number.

use crate::TlsError;
use crate::crypto::{NONCE_LEN, TAG_LEN, TlsAead};
use crate::dtls::DtlsCipherSuite;
use crate::dtls::key_schedule::TrafficKeys;
use crate::key_schedule::HashOutput;

/// `DTLSPlaintext.legacy_record_version` (RFC 9147, Section 4).
pub(crate) const LEGACY_RECORD_VERSION: u16 = 0xfefd;

/// Size of the `DTLSPlaintext` header: type, version, epoch, sequence number and length.
pub(crate) const PLAINTEXT_HEADER_LEN: usize = 13;

/// Size of the unified header we send: flags, a 16-bit sequence number and a length.
pub(crate) const CIPHERTEXT_HEADER_LEN: usize = 5;

/// Bytes a protected record adds to its content: header, inner content type and tag.
pub(crate) const CIPHERTEXT_OVERHEAD: usize = CIPHERTEXT_HEADER_LEN + 1 + TAG_LEN;

/// The largest record sequence number of an epoch (RFC 9147, Section 4.2.1).
const MAX_SEQUENCE: u64 = (1 << 48) - 1;

/// Record content types (RFC 9147, Section 4 and Section 7).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub(crate) enum ContentType {
    ChangeCipherSpec = 20,
    Alert = 21,
    Handshake = 22,
    ApplicationData = 23,
    Ack = 26,
}

impl ContentType {
    pub(crate) fn of(byte: u8) -> Option<Self> {
        match byte {
            20 => Some(Self::ChangeCipherSpec),
            21 => Some(Self::Alert),
            22 => Some(Self::Handshake),
            23 => Some(Self::ApplicationData),
            26 => Some(Self::Ack),
            _ => None,
        }
    }
}

/// The 128-bit cipher that encrypts record sequence numbers (RFC 9147, Section 4.2.3).
pub trait SnCipher {
    /// Initialize with `sn_key`, which has the length of the AEAD key.
    fn new(key: &[u8]) -> Result<Self, TlsError>
    where
        Self: Sized;

    /// The mask for a record whose ciphertext starts with `sample`.
    fn mask(&self, sample: &[u8; 16]) -> [u8; 16];
}

macro_rules! impl_aes_sn {
    ($aes:ty, $len:literal) => {
        impl SnCipher for $aes {
            fn new(key: &[u8]) -> Result<Self, TlsError> {
                let key: &[u8; $len] = key.try_into().map_err(|_| TlsError::InternalError)?;
                Ok(<$aes>::new(key))
            }

            fn mask(&self, sample: &[u8; 16]) -> [u8; 16] {
                let mut block = *sample;
                self.encrypt_block(&mut block);
                block
            }
        }
    };
}

impl_aes_sn!(embassy_crypto::Aes128, 16);
impl_aes_sn!(embassy_crypto::Aes256, 32);

/// Reconstruct a full sequence number from its low `bits` bits, picking the value closest to
/// `expected` (RFC 9147, Section 4.2.2).
pub(crate) fn reconstruct_sequence(expected: u64, wire: u64, bits: u32) -> u64 {
    let window = 1u64 << bits;
    let mask = window - 1;
    let candidate = (expected & !mask) | (wire & mask);
    let mut best = candidate;
    let mut best_distance = candidate.abs_diff(expected);
    if let Some(lower) = candidate.checked_sub(window) {
        if lower.abs_diff(expected) < best_distance {
            best = lower;
            best_distance = lower.abs_diff(expected);
        }
    }
    if let Some(higher) = candidate.checked_add(window) {
        if higher <= MAX_SEQUENCE && higher.abs_diff(expected) < best_distance {
            best = higher;
        }
    }
    best
}

/// A sliding replay window of 64 records (RFC 9147, Section 4.5.1).
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ReplayWindow {
    /// The highest sequence number accepted, if any.
    highest: Option<u64>,
    /// Bit `i` is set when `highest - i` was accepted.
    bitmap: u64,
}

impl ReplayWindow {
    /// The sequence number the next record most likely carries.
    pub(crate) fn expected(&self) -> u64 {
        self.highest.map_or(0, |h| h + 1)
    }

    /// Whether a record with `seq` would be new.
    pub(crate) fn is_fresh(&self, seq: u64) -> bool {
        match self.highest {
            None => true,
            Some(highest) if seq > highest => true,
            Some(highest) => {
                let offset = highest - seq;
                offset < 64 && self.bitmap & (1 << offset) == 0
            }
        }
    }

    /// Record `seq` as received. Call only after the record authenticated.
    pub(crate) fn accept(&mut self, seq: u64) {
        match self.highest {
            None => {
                self.highest = Some(seq);
                self.bitmap = 1;
            }
            Some(highest) if seq > highest => {
                let shift = seq - highest;
                self.bitmap = if shift >= 64 { 0 } else { self.bitmap << shift };
                self.bitmap |= 1;
                self.highest = Some(seq);
            }
            Some(highest) => {
                let offset = highest - seq;
                if offset < 64 {
                    self.bitmap |= 1 << offset;
                }
            }
        }
    }
}

/// The keys and sequence numbers of one epoch in one direction.
pub(crate) struct Epoch<CipherSuite: DtlsCipherSuite> {
    pub(crate) epoch: u64,
    aead: CipherSuite::Cipher,
    iv: [u8; NONCE_LEN],
    sn: CipherSuite::SnCipher,
    /// Write: the next record sequence number. Unused for reading.
    pub(crate) next_seq: u64,
    /// Read: which records were already accepted.
    pub(crate) window: ReplayWindow,
    /// The traffic secret, kept for `KeyUpdate`.
    pub(crate) secret: HashOutput<CipherSuite>,
}

impl<CipherSuite: DtlsCipherSuite> Epoch<CipherSuite> {
    pub(crate) fn new(epoch: u64, secret: &HashOutput<CipherSuite>) -> Result<Self, TlsError> {
        let keys = TrafficKeys::<CipherSuite>::derive(secret)?;
        Ok(Self {
            epoch,
            aead: <CipherSuite::Cipher as TlsAead>::new(&keys.key),
            iv: keys.iv,
            sn: <CipherSuite::SnCipher as SnCipher>::new(keys.sn_key.as_ref())?,
            next_seq: 0,
            window: ReplayWindow::default(),
            secret: *secret,
        })
    }

    fn nonce(&self, seq: u64) -> [u8; NONCE_LEN] {
        let mut nonce = self.iv;
        for (n, s) in nonce[NONCE_LEN - 8..].iter_mut().zip(seq.to_be_bytes()) {
            *n ^= s;
        }
        nonce
    }

    /// Protect a record in place. The record's content is `out[CIPHERTEXT_HEADER_LEN..][..len]`;
    /// the header, inner content type and tag are written around it. Returns the length of the
    /// record and its sequence number.
    pub(crate) fn seal(
        &mut self,
        content_type: ContentType,
        out: &mut [u8],
        content_len: usize,
    ) -> Result<(usize, u64), TlsError> {
        let len = content_len + 1 + TAG_LEN;
        let total = CIPHERTEXT_HEADER_LEN + len;
        if out.len() < total || len > usize::from(u16::MAX) {
            return Err(TlsError::InsufficientSpace);
        }
        let seq = self.next_seq;
        if seq > MAX_SEQUENCE {
            return Err(TlsError::InternalError);
        }

        // 0b001CSLEE: no connection ID, a 16-bit sequence number and a length.
        let header = [
            0b0010_1100 | (self.epoch & 0b11) as u8,
            (seq >> 8) as u8,
            seq as u8,
            (len >> 8) as u8,
            len as u8,
        ];
        out[..CIPHERTEXT_HEADER_LEN].copy_from_slice(&header);
        let body = &mut out[CIPHERTEXT_HEADER_LEN..total];
        body[content_len] = content_type as u8;
        let plaintext_len = content_len + 1;
        let tag = self
            .aead
            .encrypt(&self.nonce(seq), &header, &mut body[..plaintext_len])?;
        body[plaintext_len..].copy_from_slice(&tag);

        // The sequence number is encrypted after the payload (RFC 9147, Section 4.2.3).
        let sample: &[u8; 16] = unwrap!(body[..16].try_into().ok());
        let mask = self.sn.mask(sample);
        out[1] ^= mask[0];
        out[2] ^= mask[1];

        self.next_seq += 1;
        Ok((total, seq))
    }

    /// Protect `content`, copying it to `out` first.
    #[cfg(test)]
    pub(crate) fn seal_copy(
        &mut self,
        content_type: ContentType,
        content: &[u8],
        out: &mut [u8],
    ) -> Result<(usize, u64), TlsError> {
        out[CIPHERTEXT_HEADER_LEN..CIPHERTEXT_HEADER_LEN + content.len()].copy_from_slice(content);
        self.seal(content_type, out, content.len())
    }

    /// Remove the sequence number protection of a unified-header record. `header` is the
    /// header as received, `ciphertext` the protected payload. On success the sequence number
    /// bytes of `header` are in the clear, so that `header` is the additional data.
    pub(crate) fn unmask_sequence(
        &self,
        header: &mut [u8],
        ciphertext: &[u8],
        long_sequence: bool,
    ) -> Option<u64> {
        let sample: &[u8; 16] = ciphertext.get(..16)?.try_into().ok()?;
        let mask = self.sn.mask(sample);
        if long_sequence {
            header[1] ^= mask[0];
            header[2] ^= mask[1];
            let wire = u64::from(u16::from_be_bytes([header[1], header[2]]));
            Some(reconstruct_sequence(self.window.expected(), wire, 16))
        } else {
            header[1] ^= mask[0];
            Some(reconstruct_sequence(
                self.window.expected(),
                u64::from(header[1]),
                8,
            ))
        }
    }

    /// Authenticate and decrypt a record in place, returning the content type and the length of
    /// the content at the start of `payload`. Padding is removed.
    pub(crate) fn open(
        &self,
        seq: u64,
        header: &[u8],
        payload: &mut [u8],
    ) -> Result<(ContentType, usize), TlsError> {
        let ciphertext_len = payload
            .len()
            .checked_sub(TAG_LEN)
            .ok_or(TlsError::CryptoError)?;
        let (ciphertext, tag) = payload.split_at_mut(ciphertext_len);
        let tag: &[u8; TAG_LEN] = (&*tag).try_into().map_err(|_| TlsError::CryptoError)?;
        self.aead
            .decrypt(&self.nonce(seq), header, ciphertext, tag)?;
        // DTLSInnerPlaintext: content, content type, zero padding.
        let end = ciphertext
            .iter()
            .rposition(|b| *b != 0)
            .ok_or(TlsError::InvalidRecord)?;
        let content_type = ContentType::of(ciphertext[end]).ok_or(TlsError::InvalidRecord)?;
        Ok((content_type, end))
    }
}

/// Write a `DTLSPlaintext` header for an epoch 0 record.
pub(crate) fn write_plaintext_header(
    out: &mut [u8],
    content_type: ContentType,
    seq: u64,
    len: usize,
) -> Result<(), TlsError> {
    if out.len() < PLAINTEXT_HEADER_LEN || len > usize::from(u16::MAX) || seq > MAX_SEQUENCE {
        return Err(TlsError::InsufficientSpace);
    }
    out[0] = content_type as u8;
    out[1..3].copy_from_slice(&LEGACY_RECORD_VERSION.to_be_bytes());
    out[3..5].copy_from_slice(&0u16.to_be_bytes());
    out[5..11].copy_from_slice(&seq.to_be_bytes()[2..]);
    out[11..13].copy_from_slice(&(len as u16).to_be_bytes());
    Ok(())
}

/// One record found in a datagram, before decryption.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RawRecord {
    /// A `DTLSPlaintext` record: `content` is the byte range of the payload in the datagram.
    Plaintext {
        content_type: ContentType,
        epoch: u16,
        seq: u64,
        start: usize,
        end: usize,
    },
    /// A `DTLSCiphertext` record. `header` and `payload` are byte ranges in the datagram.
    Ciphertext {
        epoch_bits: u8,
        long_sequence: bool,
        header_start: usize,
        payload_start: usize,
        end: usize,
    },
}

/// Find the next record of a datagram, starting at `pos`. Returns the record and where the
/// following one starts, or `None` when the rest of the datagram cannot hold a record (it is
/// then dropped, RFC 9147, Section 4.5.2).
pub(crate) fn next_record(datagram: &[u8], pos: usize) -> Option<(RawRecord, usize)> {
    let rest = datagram.get(pos..)?;
    let first = *rest.first()?;
    if first & 0b1110_0000 == 0b0010_0000 {
        // Unified header. We never negotiate a connection ID, so a record with one is not ours.
        if first & 0b0001_0000 != 0 {
            return None;
        }
        let long_sequence = first & 0b0000_1000 != 0;
        let has_length = first & 0b0000_0100 != 0;
        let mut header_len = 1 + if long_sequence { 2 } else { 1 };
        let len = if has_length {
            let len_bytes = rest.get(header_len..header_len + 2)?;
            header_len += 2;
            usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]))
        } else {
            rest.len().checked_sub(header_len)?
        };
        let end = header_len.checked_add(len)?;
        if end > rest.len() {
            return None;
        }
        Some((
            RawRecord::Ciphertext {
                epoch_bits: first & 0b11,
                long_sequence,
                header_start: pos,
                payload_start: pos + header_len,
                end: pos + end,
            },
            pos + end,
        ))
    } else {
        let content_type = ContentType::of(first)?;
        let header = rest.get(..PLAINTEXT_HEADER_LEN)?;
        let epoch = u16::from_be_bytes([header[3], header[4]]);
        let mut seq_bytes = [0u8; 8];
        seq_bytes[2..].copy_from_slice(&header[5..11]);
        let seq = u64::from_be_bytes(seq_bytes);
        let len = usize::from(u16::from_be_bytes([header[11], header[12]]));
        let end = PLAINTEXT_HEADER_LEN + len;
        if end > rest.len() {
            return None;
        }
        Some((
            RawRecord::Plaintext {
                content_type,
                epoch,
                seq,
                start: pos + PLAINTEXT_HEADER_LEN,
                end: pos + end,
            },
            pos + end,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Aes128GcmSha256;

    #[test]
    fn sequence_reconstruction_picks_the_closest_value() {
        assert_eq!(reconstruct_sequence(0, 0, 16), 0);
        assert_eq!(reconstruct_sequence(5, 7, 8), 7);
        // Wraps forward past the window boundary.
        assert_eq!(reconstruct_sequence(0x1fe, 0x01, 8), 0x201);
        // A slightly older record stays in the current window's predecessor.
        assert_eq!(reconstruct_sequence(0x201, 0xff, 8), 0x1ff);
        assert_eq!(reconstruct_sequence(0x1_0000, 0xffff, 16), 0xffff);
        assert_eq!(reconstruct_sequence(0xfffe, 0x0001, 16), 0x1_0001);
    }

    #[test]
    fn replay_window_refuses_duplicates_and_old_records() {
        let mut window = ReplayWindow::default();
        assert!(window.is_fresh(0));
        window.accept(0);
        assert!(!window.is_fresh(0));
        window.accept(5);
        assert!(window.is_fresh(3));
        window.accept(3);
        assert!(!window.is_fresh(3));
        assert!(!window.is_fresh(5));
        window.accept(200);
        assert!(!window.is_fresh(100), "older than the window");
        assert!(window.is_fresh(150));
        assert_eq!(window.expected(), 201);
    }

    #[test]
    fn seal_then_open_round_trips() {
        let secret = [9u8; 32];
        let mut writer = Epoch::<Aes128GcmSha256>::new(2, &secret).unwrap();
        let reader = Epoch::<Aes128GcmSha256>::new(2, &secret).unwrap();
        let mut datagram = [0u8; 128];
        for _ in 0..3 {
            writer
                .seal_copy(ContentType::Handshake, b"skip", &mut datagram)
                .unwrap();
        }
        let (len, seq) = writer
            .seal_copy(ContentType::ApplicationData, b"hello dtls", &mut datagram)
            .unwrap();
        assert_eq!(seq, 3);
        assert_eq!(datagram[0], 0b0010_1110);
        // The sequence number on the wire is encrypted.
        assert_ne!(&datagram[1..3], &[0, 3]);

        let (record, next) = next_record(&datagram[..len], 0).unwrap();
        assert_eq!(next, len);
        let RawRecord::Ciphertext {
            epoch_bits,
            long_sequence,
            header_start,
            payload_start,
            end,
        } = record
        else {
            panic!("expected a ciphertext record");
        };
        assert_eq!(epoch_bits, 2);
        let (header, payload) = datagram[header_start..end].split_at_mut(payload_start);
        // The reader saw records 0..=2 already.
        let mut reader = reader;
        for seq in 0..3 {
            reader.window.accept(seq);
        }
        let seq = reader
            .unmask_sequence(header, payload, long_sequence)
            .unwrap();
        assert_eq!(seq, 3);
        let (content_type, content_len) = reader.open(seq, header, payload).unwrap();
        assert_eq!(content_type, ContentType::ApplicationData);
        assert_eq!(&payload[..content_len], b"hello dtls");
    }

    #[test]
    fn a_tampered_record_is_refused() {
        let secret = [9u8; 32];
        let mut writer = Epoch::<Aes128GcmSha256>::new(3, &secret).unwrap();
        let reader = Epoch::<Aes128GcmSha256>::new(3, &secret).unwrap();
        let mut datagram = [0u8; 64];
        let (len, _) = writer
            .seal_copy(ContentType::ApplicationData, b"x", &mut datagram)
            .unwrap();
        datagram[len - 1] ^= 1;
        let (header, payload) = datagram[..len].split_at_mut(CIPHERTEXT_HEADER_LEN);
        let seq = reader.unmask_sequence(header, payload, true).unwrap();
        assert!(reader.open(seq, header, payload).is_err());
    }

    #[test]
    fn plaintext_records_are_split_out_of_a_datagram() {
        let mut datagram = [0u8; 40];
        write_plaintext_header(&mut datagram, ContentType::Handshake, 7, 4).unwrap();
        write_plaintext_header(&mut datagram[17..], ContentType::Alert, 8, 2).unwrap();
        let (first, next) = next_record(&datagram[..32], 0).unwrap();
        assert_eq!(
            first,
            RawRecord::Plaintext {
                content_type: ContentType::Handshake,
                epoch: 0,
                seq: 7,
                start: 13,
                end: 17
            }
        );
        let (second, next) = next_record(&datagram[..32], next).unwrap();
        assert_eq!(
            second,
            RawRecord::Plaintext {
                content_type: ContentType::Alert,
                epoch: 0,
                seq: 8,
                start: 30,
                end: 32
            }
        );
        assert!(next_record(&datagram[..32], next).is_none());
    }
}
