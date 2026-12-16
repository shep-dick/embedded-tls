//! The DTLS 1.3 key schedule (RFC 9147, Section 5.9).
//!
//! It is the TLS 1.3 key schedule (RFC 8446, Section 7.1) with one change: every
//! `HKDF-Expand-Label` uses the label prefix `"dtls13"` in place of `"tls13 "`. DTLS 1.3 also
//! derives a third key per epoch, `sn_key`, which protects the record sequence numbers.

use crate::TlsError;
use crate::config::TlsCipherSuite;
use crate::crypto::{ByteArray, Hkdf, NONCE_LEN, TlsHash, TlsHmac};
use crate::key_schedule::{HashOutput, KeyArray};

/// The label prefix of DTLS 1.3 (RFC 9147, Section 5.9).
const LABEL_PREFIX: &[u8] = b"dtls13";

/// Longest label we use is "c hs traffic" / "s ap traffic" / "traffic upd" (12 bytes), longest
/// context is a 48-byte hash.
const LABEL_BUFFER_LEN: usize = 2 + 1 + 6 + 12 + 1 + 48;

/// `HKDF-Expand-Label(secret, label, context, okm.len())` with the DTLS 1.3 prefix.
pub(crate) fn expand_label<H: TlsHash>(
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    okm: &mut [u8],
) -> Result<(), TlsError> {
    let mut info = heapless::Vec::<u8, LABEL_BUFFER_LEN>::new();
    info.extend_from_slice(&(okm.len() as u16).to_be_bytes())
        .map_err(|_| TlsError::InternalError)?;
    info.push((LABEL_PREFIX.len() + label.len()) as u8)
        .map_err(|_| TlsError::InternalError)?;
    info.extend_from_slice(LABEL_PREFIX)
        .map_err(|_| TlsError::InternalError)?;
    info.extend_from_slice(label)
        .map_err(|_| TlsError::InternalError)?;
    info.push(context.len() as u8)
        .map_err(|_| TlsError::InternalError)?;
    info.extend_from_slice(context)
        .map_err(|_| TlsError::InternalError)?;
    Hkdf::<H>::from_prk(secret)?.expand(&info, okm)
}

/// `Derive-Secret(secret, label, transcript_hash)`.
fn derive_secret<H: TlsHash>(
    secret: &[u8],
    label: &[u8],
    transcript_hash: &[u8],
) -> Result<H::Output, TlsError> {
    let mut out = H::Output::zeroed();
    expand_label::<H>(secret, label, transcript_hash, out.as_mut())?;
    Ok(out)
}

/// The secrets of one direction of one epoch: the AEAD key, the IV and the sequence number key.
pub(crate) struct TrafficKeys<CipherSuite: TlsCipherSuite> {
    pub(crate) key: KeyArray<CipherSuite>,
    pub(crate) iv: [u8; NONCE_LEN],
    pub(crate) sn_key: KeyArray<CipherSuite>,
}

impl<CipherSuite: TlsCipherSuite> TrafficKeys<CipherSuite> {
    /// Derive `key`, `iv` and `sn_key` from a traffic secret (RFC 9147, Section 4.2.3).
    pub(crate) fn derive(secret: &HashOutput<CipherSuite>) -> Result<Self, TlsError> {
        let mut keys = Self {
            key: KeyArray::<CipherSuite>::zeroed(),
            iv: [0; NONCE_LEN],
            sn_key: KeyArray::<CipherSuite>::zeroed(),
        };
        expand_label::<CipherSuite::Hash>(secret.as_ref(), b"key", &[], keys.key.as_mut())?;
        expand_label::<CipherSuite::Hash>(secret.as_ref(), b"iv", &[], &mut keys.iv)?;
        expand_label::<CipherSuite::Hash>(secret.as_ref(), b"sn", &[], keys.sn_key.as_mut())?;
        Ok(keys)
    }
}

/// The handshake and application traffic secrets of a full (EC)DHE handshake without a
/// pre-shared key.
pub(crate) struct KeySchedule<CipherSuite: TlsCipherSuite> {
    handshake_secret: Option<HashOutput<CipherSuite>>,
    pub(crate) client_handshake: HashOutput<CipherSuite>,
    pub(crate) server_handshake: HashOutput<CipherSuite>,
    pub(crate) client_application: HashOutput<CipherSuite>,
    pub(crate) server_application: HashOutput<CipherSuite>,
}

impl<CipherSuite: TlsCipherSuite> KeySchedule<CipherSuite> {
    pub(crate) fn new() -> Self {
        Self {
            handshake_secret: None,
            client_handshake: HashOutput::<CipherSuite>::zeroed(),
            server_handshake: HashOutput::<CipherSuite>::zeroed(),
            client_application: HashOutput::<CipherSuite>::zeroed(),
            server_application: HashOutput::<CipherSuite>::zeroed(),
        }
    }

    fn zeros() -> HashOutput<CipherSuite> {
        HashOutput::<CipherSuite>::zeroed()
    }

    fn empty_hash() -> HashOutput<CipherSuite> {
        CipherSuite::Hash::new().finalize()
    }

    /// Run the key schedule up to the handshake traffic secrets. `transcript` covers
    /// `ClientHello..ServerHello`.
    pub(crate) fn handshake(
        &mut self,
        shared_secret: &[u8],
        transcript: &CipherSuite::Hash,
    ) -> Result<(), TlsError> {
        // Without a pre-shared key, the early secret is HKDF-Extract(0, 0).
        let zeros = Self::zeros();
        let early = Hkdf::<CipherSuite::Hash>::extract(zeros.as_ref(), zeros.as_ref());
        let derived = derive_secret::<CipherSuite::Hash>(
            early.prk().as_ref(),
            b"derived",
            Self::empty_hash().as_ref(),
        )?;
        let handshake = Hkdf::<CipherSuite::Hash>::extract(derived.as_ref(), shared_secret);
        let hash = transcript.clone().finalize();
        self.client_handshake = derive_secret::<CipherSuite::Hash>(
            handshake.prk().as_ref(),
            b"c hs traffic",
            hash.as_ref(),
        )?;
        self.server_handshake = derive_secret::<CipherSuite::Hash>(
            handshake.prk().as_ref(),
            b"s hs traffic",
            hash.as_ref(),
        )?;
        self.handshake_secret = Some(*handshake.prk());
        Ok(())
    }

    /// Run the key schedule up to the application traffic secrets. `transcript` covers
    /// `ClientHello..server Finished`.
    pub(crate) fn application(&mut self, transcript: &CipherSuite::Hash) -> Result<(), TlsError> {
        let handshake = self
            .handshake_secret
            .as_ref()
            .ok_or(TlsError::InternalError)?;
        let derived = derive_secret::<CipherSuite::Hash>(
            handshake.as_ref(),
            b"derived",
            Self::empty_hash().as_ref(),
        )?;
        let zeros = Self::zeros();
        let master = Hkdf::<CipherSuite::Hash>::extract(derived.as_ref(), zeros.as_ref());
        let hash = transcript.clone().finalize();
        self.client_application = derive_secret::<CipherSuite::Hash>(
            master.prk().as_ref(),
            b"c ap traffic",
            hash.as_ref(),
        )?;
        self.server_application = derive_secret::<CipherSuite::Hash>(
            master.prk().as_ref(),
            b"s ap traffic",
            hash.as_ref(),
        )?;
        self.handshake_secret = None;
        Ok(())
    }
}

/// `application_traffic_secret_N+1` (RFC 8446, Section 7.2, with the DTLS prefix).
pub(crate) fn next_traffic_secret<CipherSuite: TlsCipherSuite>(
    secret: &HashOutput<CipherSuite>,
) -> Result<HashOutput<CipherSuite>, TlsError> {
    let mut out = HashOutput::<CipherSuite>::zeroed();
    expand_label::<CipherSuite::Hash>(secret.as_ref(), b"traffic upd", &[], out.as_mut())?;
    Ok(out)
}

/// The `verify_data` of a `Finished` message sent under `base_key`, over `transcript`.
pub(crate) fn finished_verify_data<CipherSuite: TlsCipherSuite>(
    base_key: &HashOutput<CipherSuite>,
    transcript: &CipherSuite::Hash,
) -> Result<HashOutput<CipherSuite>, TlsError> {
    let mut finished_key = HashOutput::<CipherSuite>::zeroed();
    expand_label::<CipherSuite::Hash>(base_key.as_ref(), b"finished", &[], finished_key.as_mut())?;
    let mut hmac = <CipherSuite::Hash as TlsHash>::Hmac::new(finished_key.as_ref());
    hmac.update(transcript.clone().finalize().as_ref());
    Ok(hmac.finalize())
}

/// Check, in constant time, the `verify_data` of a `Finished` message sent under `base_key`.
pub(crate) fn verify_finished<CipherSuite: TlsCipherSuite>(
    base_key: &HashOutput<CipherSuite>,
    transcript_hash: &HashOutput<CipherSuite>,
    verify_data: &[u8],
) -> Result<bool, TlsError> {
    let mut finished_key = HashOutput::<CipherSuite>::zeroed();
    expand_label::<CipherSuite::Hash>(base_key.as_ref(), b"finished", &[], finished_key.as_mut())?;
    let mut hmac = <CipherSuite::Hash as TlsHash>::Hmac::new(finished_key.as_ref());
    hmac.update(transcript_hash.as_ref());
    Ok(hmac.verify(verify_data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Aes128GcmSha256;

    /// The `HkdfLabel` structure is built with the `"dtls13"` prefix and no space.
    #[test]
    fn expand_label_uses_the_dtls13_prefix() {
        let secret = [0x11u8; 32];
        let mut ours = [0u8; 16];
        expand_label::<embassy_crypto::Sha256>(&secret, b"key", &[], &mut ours).unwrap();

        // Build the expected info by hand: length 16, label "dtls13key", empty context.
        let mut info = std::vec::Vec::new();
        info.extend_from_slice(&16u16.to_be_bytes());
        info.push(9);
        info.extend_from_slice(b"dtls13key");
        info.push(0);
        let mut expected = [0u8; 16];
        Hkdf::<embassy_crypto::Sha256>::from_prk(&secret)
            .unwrap()
            .expand(&info, &mut expected)
            .unwrap();
        assert_eq!(ours, expected);

        // And it differs from the TLS 1.3 label.
        let mut tls_info = std::vec::Vec::new();
        tls_info.extend_from_slice(&16u16.to_be_bytes());
        tls_info.push(9);
        tls_info.extend_from_slice(b"tls13 key");
        tls_info.push(0);
        let mut tls = [0u8; 16];
        Hkdf::<embassy_crypto::Sha256>::from_prk(&secret)
            .unwrap()
            .expand(&tls_info, &mut tls)
            .unwrap();
        assert_ne!(ours, tls);
    }

    #[test]
    fn finished_round_trip() {
        let base = [3u8; 32];
        let mut transcript = embassy_crypto::Sha256::new();
        TlsHash::update(&mut transcript, b"hello");
        let verify = finished_verify_data::<Aes128GcmSha256>(&base, &transcript).unwrap();
        let hash = transcript.clone().finalize();
        assert!(verify_finished::<Aes128GcmSha256>(&base, &hash, &verify).unwrap());
        let mut wrong = verify;
        wrong[0] ^= 1;
        assert!(!verify_finished::<Aes128GcmSha256>(&base, &hash, &wrong).unwrap());
    }
}
