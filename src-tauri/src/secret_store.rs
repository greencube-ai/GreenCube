//! Secrets the app keeps for the person (an email app password or Google token):
//! - Windows: encrypted with Windows' own per-user protection (DPAPI).
//! - Linux: sealed with AES-256-GCM using a per-user 256-bit key stored in the
//!   desktop's Secret Service keyring (GNOME Keyring, KWallet, or KeePassXC).
//! Never written anywhere in plain text.

use base64::Engine;

/// The secret, encrypted for this Windows user, as text that is safe to store.
#[cfg(windows)]
pub fn protect(plain: &str) -> Result<String, String> {
    use windows::Win32::Foundation::{LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB};
    let bytes = plain.as_bytes();
    let input = CRYPT_INTEGER_BLOB { cbData: bytes.len() as u32, pbData: bytes.as_ptr() as *mut u8 };
    let mut output = CRYPT_INTEGER_BLOB::default();
    unsafe {
        CryptProtectData(&input, windows::core::PCWSTR::null(), None, None, None, CRYPTPROTECT_UI_FORBIDDEN, &mut output)
            .map_err(|e| format!("Windows could not protect the secret: {e}"))?;
        let sealed = std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        let _ = LocalFree(Some(HLOCAL(output.pbData as *mut core::ffi::c_void)));
        Ok(base64::engine::general_purpose::STANDARD.encode(sealed))
    }
}

/// The secret back, for this Windows user only.
#[cfg(windows)]
pub fn reveal(sealed: &str) -> Result<String, String> {
    use windows::Win32::Foundation::{LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB};
    let bytes = base64::engine::general_purpose::STANDARD.decode(sealed).map_err(|_| "The saved secret is damaged.".to_string())?;
    let input = CRYPT_INTEGER_BLOB { cbData: bytes.len() as u32, pbData: bytes.as_ptr() as *mut u8 };
    let mut output = CRYPT_INTEGER_BLOB::default();
    unsafe {
        CryptUnprotectData(&input, None, None, None, None, CRYPTPROTECT_UI_FORBIDDEN, &mut output)
            .map_err(|e| format!("Windows could not open the saved secret: {e}"))?;
        let plain = std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        let _ = LocalFree(Some(HLOCAL(output.pbData as *mut core::ffi::c_void)));
        String::from_utf8(plain).map_err(|_| "The saved secret is damaged.".to_string())
    }
}

#[cfg(target_os = "linux")]
mod linux_keyring {
    use aes_gcm::aead::{Aead, KeyInit};
    use aes_gcm::{Aes256Gcm, Nonce};
    use base64::Engine;
    use std::sync::Mutex;

    const SERVICE: &str = "greencube";
    const ACCOUNT: &str = "secret-store-key";
    const PREFIX: &str = "gc-v1:";
    const NONCE_LEN: usize = 12;

    static CACHED_KEY: Mutex<Option<[u8; 32]>> = Mutex::new(None);

    fn keyring_unavailable(err: &keyring::Error) -> String {
        format!(
            "Could not reach your Linux keyring (GNOME Keyring or KWallet): {err}. \
             Unlock or start your system keyring to save email passwords and connected accounts."
        )
    }

    fn load_key(create_if_missing: bool) -> Result<[u8; 32], String> {
        if let Ok(guard) = CACHED_KEY.lock() {
            if let Some(key) = *guard {
                return Ok(key);
            }
        }
        let entry = keyring::Entry::new(SERVICE, ACCOUNT).map_err(|e| keyring_unavailable(&e))?;
        let key = match entry.get_password() {
            Ok(encoded) => {
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(encoded.trim())
                    .map_err(|_| "The keyring secret is damaged.".to_string())?;
                let bytes: [u8; 32] = raw
                    .try_into()
                    .map_err(|_| "The keyring secret has an invalid length.".to_string())?;
                bytes
            }
            Err(keyring::Error::NoEntry) if create_if_missing => {
                let mut bytes = [0u8; 32];
                getrandom::getrandom(&mut bytes)
                    .map_err(|e| format!("Could not generate a keyring key: {e}"))?;
                let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
                entry.set_password(&encoded).map_err(|e| keyring_unavailable(&e))?;
                bytes
            }
            Err(keyring::Error::NoEntry) => {
                return Err("No saved keyring key was found on this system.".to_string());
            }
            Err(e) => return Err(keyring_unavailable(&e)),
        };
        if let Ok(mut guard) = CACHED_KEY.lock() {
            *guard = Some(key);
        }
        Ok(key)
    }

    pub(super) fn seal_with_key(key: &[u8; 32], plain: &str) -> Result<String, String> {
        let cipher = Aes256Gcm::new_from_slice(key)
            .map_err(|_| "Could not initialize secret encryption.".to_string())?;
        let mut nonce_bytes = [0u8; NONCE_LEN];
        getrandom::getrandom(&mut nonce_bytes)
            .map_err(|e| format!("Could not generate a random nonce: {e}"))?;
        let ciphertext = cipher
            .encrypt(Nonce::from_slice(&nonce_bytes), plain.as_bytes())
            .map_err(|_| "Could not encrypt the secret.".to_string())?;
        let mut combined = Vec::with_capacity(NONCE_LEN + ciphertext.len());
        combined.extend_from_slice(&nonce_bytes);
        combined.extend_from_slice(&ciphertext);
        Ok(format!(
            "{PREFIX}{}",
            base64::engine::general_purpose::STANDARD.encode(combined)
        ))
    }

    pub(super) fn open_with_key(key: &[u8; 32], sealed: &str) -> Result<String, String> {
        let body = sealed
            .strip_prefix(PREFIX)
            .ok_or_else(|| "The saved secret is damaged.".to_string())?;
        let combined = base64::engine::general_purpose::STANDARD
            .decode(body)
            .map_err(|_| "The saved secret is damaged.".to_string())?;
        if combined.len() <= NONCE_LEN {
            return Err("The saved secret is damaged.".to_string());
        }
        let (nonce_bytes, ciphertext) = combined.split_at(NONCE_LEN);
        let cipher = Aes256Gcm::new_from_slice(key)
            .map_err(|_| "Could not initialize secret decryption.".to_string())?;
        let plain = cipher
            .decrypt(Nonce::from_slice(nonce_bytes), ciphertext)
            .map_err(|_| "Could not open the saved secret with your Linux keyring.".to_string())?;
        String::from_utf8(plain).map_err(|_| "The saved secret is damaged.".to_string())
    }

    pub(super) fn protect(plain: &str) -> Result<String, String> {
        let key = load_key(true)?;
        seal_with_key(&key, plain)
    }

    pub(super) fn reveal(sealed: &str) -> Result<String, String> {
        let key = load_key(false)?;
        open_with_key(&key, sealed)
    }
}

#[cfg(target_os = "linux")]
pub fn protect(plain: &str) -> Result<String, String> {
    linux_keyring::protect(plain)
}

#[cfg(target_os = "linux")]
pub fn reveal(sealed: &str) -> Result<String, String> {
    linux_keyring::reveal(sealed)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn protect(_plain: &str) -> Result<String, String> {
    Err("Saving this secret is not available on this system yet.".to_string())
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn reveal(_sealed: &str) -> Result<String, String> {
    Err("Saving this secret is not available on this system yet.".to_string())
}

#[cfg(all(test, windows))]
mod tests {
    #[test]
    fn a_secret_comes_back_and_is_not_stored_in_plain_text() {
        let sealed = super::protect("abcd efgh ijkl mnop").unwrap();
        assert!(!sealed.contains("abcd"));
        assert_eq!(super::reveal(&sealed).unwrap(), "abcd efgh ijkl mnop");
        assert!(super::reveal("not a sealed secret").is_err());
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_tests {
    use super::linux_keyring::{open_with_key, seal_with_key};

    #[test]
    fn linux_sealed_secret_round_trips_and_rejects_tampering_or_wrong_key() {
        let key = [0x42u8; 32];
        let other_key = [0x24u8; 32];
        let secret = "abcd efgh ijkl mnop";

        let sealed_a = seal_with_key(&key, secret).unwrap();
        let sealed_b = seal_with_key(&key, secret).unwrap();
        assert!(sealed_a.starts_with("gc-v1:"));
        assert!(!sealed_a.contains("abcd"));
        // Fresh random nonce every seal.
        assert_ne!(sealed_a, sealed_b);

        assert_eq!(open_with_key(&key, &sealed_a).unwrap(), secret);
        assert_eq!(open_with_key(&key, &sealed_b).unwrap(), secret);

        // Wrong key or tampered payload must be rejected.
        assert!(open_with_key(&other_key, &sealed_a).is_err());
        let mut tampered = sealed_a.clone();
        let last = tampered.pop().unwrap();
        tampered.push(if last == 'A' { 'B' } else { 'A' });
        assert!(open_with_key(&key, &tampered).is_err());
        assert!(open_with_key(&key, "not a sealed secret").is_err());
    }
}
