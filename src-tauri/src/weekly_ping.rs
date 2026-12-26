//! Super-private, zero-ID anonymous weekly active count.
//!
//! Privacy contract (kept in sync with greencube.app/your-data and Settings > Help):
//! - Sends at most ONE tiny POST per ISO calendar week, only when enabled (can
//!   be switched off at any time in Settings > Help).
//! - Payload has strictly 4 coarse fields: current ISO week (`w`), install ISO
//!   week cohort (`i`), app version (`v`), and OS family (`o`).
//! - Zero account, zero email, zero device ID, zero hardware fingerprint, zero
//!   chat content, and the worker stores only aggregate counts (no raw IP, no
//!   per-user rows).
//! - Never runs in debug builds or when `GREENCUBE_DISABLE_WEEKLY_PING` is set.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use tauri::State;

use crate::commands::AppState;
use crate::db::Db;

const ANON_WEEKLY_PING_ENABLED_SETTING: &str = "anon_weekly_ping_enabled";
const ANON_INSTALL_WEEK_SETTING: &str = "anon_install_week";
const ANON_LAST_PING_WEEK_SETTING: &str = "anon_last_ping_week";
const WEEKLY_PING_ENDPOINT: &str = "https://gc-visits.greencube.workers.dev/a";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WeeklyPingPayload {
    /// Current ISO week (e.g. "2026-W52").
    pub w: String,
    /// ISO week when this copy of GreenCube was first opened (cohort only, no ID).
    pub i: String,
    /// App version (e.g. "0.1.58").
    pub v: String,
    /// Coarse OS family ("win" | "linux" | "mac" | "other").
    pub o: &'static str,
}

pub fn iso_week_string(date: time::Date) -> String {
    let (year, week, _) = date.to_iso_week_date();
    format!("{year:04}-W{week:02}")
}

pub fn current_iso_week_utc() -> String {
    iso_week_string(time::OffsetDateTime::now_utc().date())
}

pub fn os_tag() -> &'static str {
    if cfg!(target_os = "windows") {
        "win"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "mac"
    } else {
        "other"
    }
}

pub fn should_send_weekly_ping(
    enabled: bool,
    current_week: &str,
    last_ping_week: Option<&str>,
) -> bool {
    enabled && last_ping_week != Some(current_week)
}

pub fn build_payload(
    current_week: &str,
    install_week: &str,
    version: &str,
) -> WeeklyPingPayload {
    WeeklyPingPayload {
        w: current_week.to_string(),
        i: install_week.to_string(),
        v: version.to_string(),
        o: os_tag(),
    }
}

pub fn is_enabled(db: &Db) -> bool {
    db.get_app_setting_value(ANON_WEEKLY_PING_ENABLED_SETTING)
        .ok()
        .flatten()
        .as_deref()
        != Some("0")
}

pub fn set_enabled(db: &Db, enabled: bool) -> Result<(), String> {
    db.set_app_setting_value(
        ANON_WEEKLY_PING_ENABLED_SETTING,
        Some(if enabled { "1" } else { "0" }),
    )
    .map_err(|e| format!("Could not save weekly count setting: {e}"))
}

#[tauri::command]
pub fn get_anon_weekly_ping_enabled(state: State<AppState>) -> bool {
    state
        .db
        .lock()
        .map(|db| is_enabled(&db))
        .unwrap_or(true)
}

#[tauri::command]
pub fn set_anon_weekly_ping_enabled(
    enabled: bool,
    state: State<AppState>,
) -> Result<(), String> {
    let db = state
        .db
        .lock()
        .map_err(|_| "Settings store is busy.".to_string())?;
    set_enabled(&db, enabled)
}

/// Fire-and-forget startup hook: waits 12 s on a background thread so launch is
/// never delayed, then sends at most one anonymous weekly aggregate ping.
pub fn start_background(db: Arc<Mutex<Db>>, version: String) {
    if cfg!(debug_assertions) || std::env::var_os("GREENCUBE_DISABLE_WEEKLY_PING").is_some() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("greencube-weekly-ping".to_string())
        .spawn(move || {
            std::thread::sleep(Duration::from_secs(12));
            let current_week = current_iso_week_utc();
            let payload = {
                let Ok(guard) = db.lock() else {
                    return;
                };
                let enabled = is_enabled(&guard);
                let install_week = match guard
                    .get_app_setting_value(ANON_INSTALL_WEEK_SETTING)
                    .ok()
                    .flatten()
                    .filter(|s| !s.trim().is_empty())
                {
                    Some(existing) => existing,
                    None => {
                        let _ = guard.set_app_setting_value(
                            ANON_INSTALL_WEEK_SETTING,
                            Some(&current_week),
                        );
                        current_week.clone()
                    }
                };
                let last_ping_week = guard
                    .get_app_setting_value(ANON_LAST_PING_WEEK_SETTING)
                    .ok()
                    .flatten();
                if !should_send_weekly_ping(enabled, &current_week, last_ping_week.as_deref()) {
                    return;
                }
                build_payload(&current_week, &install_week, &version)
            };

            let Ok(body) = serde_json::to_string(&payload) else {
                return;
            };
            let Ok(client) = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(5))
                .user_agent("GreenCube")
                .build()
            else {
                return;
            };
            let sent = client
                .post(WEEKLY_PING_ENDPOINT)
                .header(reqwest::header::CONTENT_TYPE, "text/plain; charset=utf-8")
                .body(body)
                .send()
                .map(|resp| resp.status().is_success())
                .unwrap_or(false);

            if sent {
                if let Ok(guard) = db.lock() {
                    let _ = guard.set_app_setting_value(
                        ANON_LAST_PING_WEEK_SETTING,
                        Some(&current_week),
                    );
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_week_handles_year_boundaries() {
        let dec26 = time::Date::from_calendar_date(2026, time::Month::December, 26).unwrap();
        let dec31 = time::Date::from_calendar_date(2026, time::Month::December, 31).unwrap();
        let jan04 = time::Date::from_calendar_date(2027, time::Month::January, 4).unwrap();
        assert_eq!(iso_week_string(dec26), "2026-W52");
        assert_eq!(iso_week_string(dec31), "2026-W53");
        assert_eq!(iso_week_string(jan04), "2027-W01");
    }

    #[test]
    fn weekly_gate_respects_toggle_and_once_per_week() {
        assert!(!should_send_weekly_ping(false, "2026-W52", None));
        assert!(should_send_weekly_ping(true, "2026-W52", None));
        assert!(!should_send_weekly_ping(true, "2026-W52", Some("2026-W52")));
        assert!(should_send_weekly_ping(true, "2026-W53", Some("2026-W52")));
    }

    #[test]
    fn payload_contains_only_four_coarse_fields() {
        let payload = build_payload("2026-W52", "2026-W52", "0.1.58");
        let val = serde_json::to_value(&payload).unwrap();
        let obj = val.as_object().unwrap();
        assert_eq!(obj.len(), 4);
        assert_eq!(obj.get("w").and_then(|v| v.as_str()), Some("2026-W52"));
        assert_eq!(obj.get("i").and_then(|v| v.as_str()), Some("2026-W52"));
        assert_eq!(obj.get("v").and_then(|v| v.as_str()), Some("0.1.58"));
        assert!(matches!(
            obj.get("o").and_then(|v| v.as_str()),
            Some("win" | "linux" | "mac" | "other")
        ));
    }

    #[test]
    fn db_toggle_defaults_on_and_roundtrips() {
        let dir = std::env::temp_dir().join(format!(
            "greencube-weekly-ping-test-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db = Db::open(&dir.join("conversations.db")).unwrap();
        assert!(is_enabled(&db));
        set_enabled(&db, false).unwrap();
        assert!(!is_enabled(&db));
        set_enabled(&db, true).unwrap();
        assert!(is_enabled(&db));
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
