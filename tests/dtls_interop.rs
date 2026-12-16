//! DTLS 1.3 interoperability with wolfSSL's example client and server.
//!
//! These tests need a wolfSSL source tree built with DTLS 1.3, for example:
//!
//! ```text
//! ./autogen.sh
//! ./configure --enable-dtls --enable-dtls13 --enable-dtls-frag-ch
//! make
//! ```
//!
//! Point `WOLFSSL_DIR` at that tree and run `cargo test --features dtls --test dtls_interop`.
//! Without `WOLFSSL_DIR` the tests pass without doing anything.
#![cfg(feature = "dtls")]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use embedded_tls::dtls::{DatagramSocket, DtlsConfig, DtlsConnection, DtlsServerContext};
use embedded_tls::{
    Aes128GcmSha256, Certificate, InsecureNoVerify, PrivateKey, TlsConfig, TlsContext, TlsError,
};
use tokio::net::UdpSocket;

// Link the software crypto drivers.
use embassy_crypto_rand as _;
use embassy_crypto_rustcrypto as _;

const COOKIE_SECRET: [u8; 32] = [7; 32];

fn wolfssl_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("WOLFSSL_DIR")?);
    assert!(
        dir.join("examples/client/client").exists(),
        "WOLFSSL_DIR has no built examples/client/client"
    );
    Some(dir)
}

/// A connected UDP socket with a one-second receive timeout, as RFC 9147 recommends.
struct Udp(UdpSocket);

impl DatagramSocket for Udp {
    type Error = std::io::Error;

    async fn send(&mut self, datagram: &[u8]) -> Result<(), Self::Error> {
        self.0.send(datagram).await.map(|_| ())
    }

    async fn recv(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error> {
        tokio::time::timeout(Duration::from_secs(1), self.0.recv(buf))
            .await
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))?
    }
}

/// Call again after a socket timeout, as an application does.
macro_rules! retrying {
    ($call:expr) => {
        loop {
            match $call {
                Err(TlsError::Io(embedded_io::ErrorKind::TimedOut)) => continue,
                result => break result,
            }
        }
    };
}

/// Kills the wolfSSL process if a test fails before it exits.
struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
    }
}

impl Process {
    fn finish(mut self) -> std::process::Output {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while self.0.try_wait().unwrap().is_none() {
            assert!(std::time::Instant::now() < deadline, "wolfSSL did not exit");
            std::thread::sleep(Duration::from_millis(20));
        }
        let child = std::mem::replace(
            &mut self.0,
            Command::new("true").spawn().expect("spawn true"),
        );
        child.wait_with_output().unwrap()
    }
}

fn free_port() -> u16 {
    std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn within<T>(f: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), f)
        .await
        .expect("timed out")
}

/// Our client against wolfSSL's example server. `extra` adds server options.
async fn client_against_wolfssl(extra: &[&str]) {
    client_against_wolfssl_with(extra, false).await;
}

/// With `client_cert`, the server asks for our certificate and checks it against our test CA.
async fn client_against_wolfssl_with(extra: &[&str], client_cert: bool) {
    let Some(dir) = wolfssl_dir() else { return };
    let port = free_port();
    let server = Process(
        Command::new(dir.join("examples/server/server"))
            .current_dir(&dir)
            .args(["-u", "-v", "4", "-p", &port.to_string()])
            .args(["-c", "certs/server-ecc.pem", "-k", "certs/ecc-key.pem"])
            .args(["-l", "TLS13-AES128-GCM-SHA256"])
            // Ask for our certificate, or don't.
            .args(if client_cert {
                vec![
                    "-A".to_string(),
                    format!("{}/tests/data/ca-cert.pem", env!("CARGO_MANIFEST_DIR")),
                ]
            } else {
                vec!["-d".to_string()]
            })
            .args(extra)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start wolfSSL server"),
    );
    // Give the server time to bind.
    tokio::time::sleep(Duration::from_millis(300)).await;

    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    socket.connect(("127.0.0.1", port)).await.unwrap();
    let (mut rx, mut tx, mut hs) = (vec![0; 4096], vec![0; 4096], vec![0; 4096]);
    let mut dtls: DtlsConnection<'_, _, Aes128GcmSha256> =
        DtlsConnection::new(Udp(socket), DtlsConfig::new(), &mut rx, &mut tx, &mut hs);
    let config = TlsConfig::new().with_server_name("www.wolfssl.com");
    let cert = pem_parser::pem_to_der(include_str!("data/client-cert.pem"));
    let key_der = pem_parser::pem_to_der(include_str!("data/client-key.pem"));
    let key = PrivateKey::from_sec1_der(&key_der).unwrap();
    let mut context = TlsContext::new(&config, InsecureNoVerify);
    if client_cert {
        context = context.with_client_cert(Certificate::X509(&cert[..]), &key);
    }
    within(dtls.open(context))
        .await
        .expect("handshake with wolfSSL server");
    dtls.send(b"hello wolfssl").await.unwrap();
    let mut buf = [0; 512];
    let len = within(async { retrying!(dtls.recv(&mut buf).await) })
        .await
        .expect("reply");
    let reply = String::from_utf8_lossy(&buf[..len]).into_owned();
    let _ = within(dtls.close()).await;

    let output = server.finish();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("hello wolfssl"),
        "wolfSSL server did not get our message:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(reply.contains("I hear you"), "unexpected reply {reply:?}");
}

#[tokio::test]
async fn our_client_and_wolfssl_server() {
    client_against_wolfssl(&[]).await;
}

/// wolfSSL's server answers the first `ClientHello` with a stateless cookie.
#[tokio::test]
async fn our_client_and_wolfssl_server_with_a_cookie() {
    client_against_wolfssl(&["-J"]).await;
}

/// wolfSSL's server updates its keys before it replies.
#[tokio::test]
async fn our_client_and_wolfssl_server_key_update() {
    client_against_wolfssl(&["-U"]).await;
}

/// wolfSSL's server asks for a client certificate and verifies ours.
#[tokio::test]
async fn our_client_certificate_and_wolfssl_server() {
    client_against_wolfssl_with(&[], true).await;
}

/// Our server against wolfSSL's example client. `extra` adds client options.
fn server_against_wolfssl(extra: &[&str], require_cookie: bool) {
    let Some(dir) = wolfssl_dir() else { return };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let socket = runtime.block_on(UdpSocket::bind("127.0.0.1:0")).unwrap();
    let port = socket.local_addr().unwrap().port();
    let ca = format!("{}/tests/data/ca-cert.pem", env!("CARGO_MANIFEST_DIR"));
    let client = Process(
        Command::new(dir.join("examples/client/client"))
            .current_dir(&dir)
            .args(["-u", "-v", "4", "-h", "127.0.0.1", "-p", &port.to_string()])
            .args(["-A", &ca, "-l", "TLS13-AES128-GCM-SHA256"])
            .args(extra)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start wolfSSL client"),
    );

    let cert = pem_parser::pem_to_der(include_str!("data/server-cert.pem"));
    let key_der = pem_parser::pem_to_der(include_str!("data/server-key.pem"));
    let key = PrivateKey::from_sec1_der(&key_der).unwrap();
    let certificates = [Certificate::X509(&cert[..])];

    let received = runtime.block_on(within(async {
        // Serve the first peer that writes to us.
        let mut probe = [0; 1];
        let (_, peer): (usize, SocketAddr) = socket.peek_from(&mut probe).await.unwrap();
        socket.connect(peer).await.unwrap();
        let peer_bytes = peer.to_string();
        let (mut rx, mut tx, mut hs) = (vec![0; 4096], vec![0; 4096], vec![0; 4096]);
        let mut dtls: DtlsConnection<'_, _, Aes128GcmSha256> =
            DtlsConnection::new(Udp(socket), DtlsConfig::new(), &mut rx, &mut tx, &mut hs);
        let mut context =
            DtlsServerContext::new(&certificates, &key, &COOKIE_SECRET, peer_bytes.as_bytes());
        if !require_cookie {
            context = context.without_cookie();
        }
        retrying!(dtls.accept(context).await).expect("handshake with wolfSSL client");
        let mut buf = [0; 512];
        let len = retrying!(dtls.recv(&mut buf).await).expect("message from wolfSSL client");
        let received = buf[..len].to_vec();
        dtls.send(b"I hear you, wolfSSL").await.unwrap();
        // wolfSSL's client closes after the reply; wait for its close_notify.
        match retrying!(dtls.recv(&mut buf).await) {
            Ok(_) | Err(TlsError::ConnectionClosed) => {}
            Err(e) => panic!("after the reply: {e:?}"),
        }
        received
    }));

    let output = client.finish();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "wolfSSL client failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("I hear you, wolfSSL"),
        "client output:\n{stdout}"
    );
    assert!(!received.is_empty());
}

/// wolfSSL's client verifies our certificate against our test CA.
#[test]
fn wolfssl_client_and_our_server_with_a_cookie() {
    server_against_wolfssl(&[], true);
}

#[test]
fn wolfssl_client_and_our_server_without_a_cookie() {
    server_against_wolfssl(&[], false);
}

/// wolfSSL's client sends no key share, so our server asks for one in its group, and the
/// cookie rides along in the same `HelloRetryRequest`.
#[test]
fn wolfssl_client_without_a_key_share() {
    server_against_wolfssl(&["-J"], true);
}
