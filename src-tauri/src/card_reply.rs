//! What a message does to the email or WhatsApp card waiting on screen: change its words, send it to themselves instead,
//! send it (only the button does that, and the app says so), or nothing, because it is about something else. Heard by
//! meaning. Two lists of words decided before, one for the screen and one for the engine, and disagreed: "too cold, warm
//! it up a little" was a change for neither.

use crate::card_reply_weights::{BIAS, COPY_BIAS, COPY_WEIGHTS, IN_TEXT_BIAS, IN_TEXT_WEIGHTS, MOVE_AND_CHANGE_BIAS, MOVE_AND_CHANGE_WEIGHTS, MOVE_BIAS, MOVE_WEIGHTS, WEIGHTS};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reply {
    Other,
    Change,
    ToThemselves,
    Send,
}

/// Under this the message goes to the engine as any other: a wrong yes answers for it.
const FLOOR: f32 = 0.5;
/// Longer than this is not a word about a card.
const MOST_WORDS: usize = 30;

pub fn to_the_card(message: &str) -> Reply {
    if message.split_whitespace().count() > MOST_WORDS {
        return Reply::Other;
    }
    let heard = crate::embed_router::for_classifier(message).map_or_else(|| by_words(message), |vector| from(&vector));
    // An address drowns the words around it: of 22 changes with one in them, 8 were heard. "Say he should write to
    // office@…" sounded like "send it".
    if heard != Reply::Change && says_an_address(message) {
        return Reply::Change;
    }
    // Short register/tone switches on a waiting email card ("de usted", "tutea", "de vostè").
    if heard == Reply::Other && message.split_whitespace().count() <= 8 && is_short_register_edit(message) {
        return Reply::Change;
    }
    heard
}

/// Concise Spanish/Catalan/English register edits that apply to the draft on screen.
fn is_short_register_edit(message: &str) -> bool {
    const REGISTER: &[&str] = &[
        " de usted ", " de tu ", " de voste ", " tutea", " tutear", " tratalo ", " tratala ",
        " tracta l ", " mas formal ", " mes formal ", " more formal ", " less formal ",
        " mas cercano ", " mes proper ", " ponlo mas ", " ponla mas ", " posa ho mes ",
    ];
    let plain = format!(" {} ", crate::routing::normalize(message));
    REGISTER.iter().any(|cue| plain.contains(cue))
}

/// How sure an address has to be meant for the text of the email. A wrong guess rewrites the waiting email, a missed one
/// is answered in the chat.
const IN_TEXT_FLOOR: f32 = 0.8;

/// Whether the address typed is to stand in the text of the waiting email: "mention he can ask at studio@…".
pub fn says_an_address(message: &str) -> bool {
    message.split_whitespace().count() <= MOST_WORDS && about_the_address(message, IN_TEXT_BIAS, &IN_TEXT_WEIGHTS, IN_TEXT_FLOOR)
}

/// Whether a message with an address in it means what these weights were trained on. Nothing is guessed at without the
/// meaning model.
fn about_the_address(message: &str, bias: f32, weights: &[f32; 768], floor: f32) -> bool {
    address_scores(message, bias, weights).is_some_and(|sure| sure >= floor)
}

/// How sure it is; None without an address in it, or without the meaning model.
fn address_scores(message: &str, bias: f32, weights: &[f32; 768]) -> Option<f32> {
    if crate::mail_agent::addresses_in(message).is_empty() {
        return None;
    }
    let vector = crate::embed_router::for_classifier(&crate::new_email::with_one_address(message))?;
    let score = bias + weights.iter().zip(&vector).map(|(w, x)| w * x).sum::<f32>();
    Some(1.0 / (1.0 + (-score).exp()))
}

fn from(vector: &[f32]) -> Reply {
    let (best, sure) = likeliest(vector);
    if sure < FLOOR {
        Reply::Other
    } else {
        best
    }
}

/// The likeliest reply, and how likely it is.
fn likeliest(vector: &[f32]) -> (Reply, f32) {
    let scores: Vec<f32> = BIAS.iter().zip(&WEIGHTS).map(|(b, row)| b + row.iter().zip(vector).map(|(w, x)| w * x).sum::<f32>()).collect();
    let top = scores.iter().copied().fold(f32::MIN, f32::max);
    let total: f32 = scores.iter().map(|s| (s - top).exp()).sum();
    let best = scores.iter().position(|s| *s == top).unwrap_or(0);
    ([Reply::Other, Reply::Change, Reply::ToThemselves, Reply::Send][best], 1.0 / total)
}

/// A computer without room for the meaning model: the plainest ways to say it.
fn by_words(message: &str) -> Reply {
    const TO_ME: &[&str] = &[" to me ", " to myself ", " a mi ", " mandamelo ", " enviamelo ", " a mi mateix "];
    const SEND: &[&str] = &["send", "send it", "ok send", "envialo", "mandalo", "envia l", "envia ho"];
    const CHANGE: &[&str] = &[
        " make it ", " shorter ", " longer ", " formal ", " add ", " change ", " remove ", " rewrite ", " hazlo ", " hazla ", " corto ", " corta ", " largo ", " larga ", " anade ",
        " cambia ", " quita ", " fes ho ", " fes lo ", " afegeix ", " canvia ", " treu ", " de usted ", " de voste ", " tutea",
    ];
    let plain = format!(" {} ", crate::routing::normalize(message));
    let says = |list: &[&str]| list.iter().any(|words| plain.contains(words));
    let asks_explanation = message.contains('?')
        && [" explain ", " difference ", " what is ", " how do ", " explica ", " diferencia ", " que es "]
            .iter()
            .any(|q| plain.contains(q));
    if SEND.contains(&plain.trim()) {
        Reply::Send
    } else if says(TO_ME) {
        Reply::ToThemselves
    } else if !asks_explanation && says(CHANGE) {
        Reply::Change
    } else {
        Reply::Other
    }
}

/// "Send it to ben@example.org instead" sounds like "to me instead", and the card for somebody else went to the person's
/// own address. An address in the message that is not theirs names who it is for: that is the next email, never "to
/// themselves", and never "press Send" on a card that goes to somebody else.
fn for_whom(heard: Reply, addresses: &[String], own: Option<&str>) -> Reply {
    let somebody_else = addresses.iter().any(|address| !own.is_some_and(|own| own.eq_ignore_ascii_case(address)));
    match heard {
        Reply::ToThemselves | Reply::Send if somebody_else => Reply::Other,
        heard => heard,
    }
}

/// The one address typed (as `addresses_in` reads them) that the waiting email does not go to yet: with none or several there is nothing to move it to.
fn another_address(addresses: &[String], goes_to: &str) -> Option<String> {
    let there = crate::mail_agent::addresses_in(goes_to);
    let mut others = addresses.iter().filter(|address| !there.contains(address));
    let first = others.next()?;
    others.all(|address| address == first).then(|| first.clone())
}

/// How sure "to Ana instead" has to be. Unsure, the engine writes Ana an email of her own, and this one stays as it is.
const MOVE_FLOOR: f32 = 0.65;

/// How sure the words after the address have to sound like a change to the text. A reason to move it sounds a little like
/// one ("he does the accounts").
const CHANGE_FLOOR: f32 = 0.8;

/// Whether the waiting email is to go to the address typed, as it is. Nobody is guessed at without the meaning model.
fn moves_it(message: &str) -> bool {
    message.split_whitespace().count() <= MOST_WORDS
        && about_the_address(message, MOVE_BIAS, &MOVE_WEIGHTS, MOVE_FLOOR)
        && !changes_it_too(message, CHANGE_FLOOR)
}

/// How sure "the same to Ana" has to be. Unsure, the engine writes it.
const COPY_FLOOR: f32 = 0.65;

/// Whether the same email, as it is, is to go to the address typed as well. Asked for it, Gemma E2B wrote "Please find the
/// requested email below", and E4B that it cannot send emails. "The same to Ana but in French" is for the engine.
fn copies_it(message: &str) -> bool {
    message.split_whitespace().count() <= MOST_WORDS
        && about_the_address(message, COPY_BIAS, &COPY_WEIGHTS, COPY_FLOOR)
        && !changes_it_too(message, FLOOR)
}

/// "To ana@example.com instead, and shorter": the card would go to her with its old text. The engine writes it anew.
fn changes_it_too(message: &str, floor: f32) -> bool {
    let (_, after) = around_the_address(message);
    after.split_whitespace().count() >= 2
        && crate::embed_router::for_classifier(after).is_some_and(|vector| {
            let (reply, sure) = likeliest(&vector);
            reply == Reply::Change && sure >= floor
        })
}

/// How sure "not Ben, ana@example.com, and shorter" has to be.
const MOVE_AND_CHANGE_FLOOR: f32 = 0.65;

/// Who the waiting email goes to from now on when a message moves it and changes its text too: "not Ben, ana@example.com,
/// and cut it to one line" wrote "Hi Ana," on the card to Ben.
pub fn moves_and_changes(message: &str, goes_to: &str) -> Option<String> {
    let both = message.split_whitespace().count() <= MOST_WORDS
        && about_the_address(message, MOVE_AND_CHANGE_BIAS, &MOVE_AND_CHANGE_WEIGHTS, MOVE_AND_CHANGE_FLOOR)
        && !about_the_address(message, COPY_BIAS, &COPY_WEIGHTS, FLOOR);
    if both { a_change_goes_to(message, goes_to) } else { None }
}

/// Who the waiting email goes to when a message was heard as a change to it: an address typed is where it goes or is
/// said in its text, and what is not likely said there is where it goes. Never guessed at without the meaning model.
pub fn a_change_goes_to(message: &str, goes_to: &str) -> Option<String> {
    let to = another_address(&crate::mail_agent::addresses_in(message), goes_to)?;
    let (up_to_it, _) = around_the_address(message);
    let not_said = |words: &str| address_scores(words, IN_TEXT_BIAS, &IN_TEXT_WEIGHTS).is_some_and(|sure| sure < FLOOR);
    (not_said(message) && not_said(up_to_it)).then_some(to)
}

/// Whether "now Hugo's" asks for more than his email as it is: "but shorter", "and say he can sleep here". `name` is his.
/// The words after his name alone: the whole of "now Hugo's" sounds like a change too.
pub fn changes_theirs(message: &str, name: &str) -> bool {
    let after = after_the_name(message, name);
    !after.is_empty()
        && crate::embed_router::for_classifier(&after).is_some_and(|vector| {
            let (reply, sure) = likeliest(&vector);
            reply == Reply::Change && sure >= CHANGE_FLOOR
        })
}

fn after_the_name(message: &str, name: &str) -> String {
    let words: Vec<&str> = message.split_whitespace().collect();
    let at = words.iter().rposition(|word| crate::routing::normalize(word).split_whitespace().any(|part| part == name));
    at.map_or(String::new(), |at| words[at + 1..].join(" "))
}

/// The words up to the last address typed, with it, and the words after it.
fn around_the_address(message: &str) -> (&str, &str) {
    let end = message.rfind('@').and_then(|at| message[at..].find(char::is_whitespace).map(|space| at + space)).unwrap_or(message.len());
    let mark = |c: char| c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '-');
    (message[..end].trim_matches(mark), message[end..].trim_matches(mark))
}

/// The waiting email once the engine has changed it: who it goes to, and its text. `moved_from` is who it went to when the
/// message moved it as well, who may still be greeted in it.
#[tauri::command(async)]
pub fn changed_card(prompt: String, body: String, to: String, moved_from: Option<String>) -> (String, String) {
    if let Some(before) = moved_from {
        return (to, crate::email_ready::email_for_another(body, before));
    }
    let greeted = another_address(&crate::mail_agent::addresses_in(&prompt), &to).filter(|new| crate::email_ready::is_now_theirs(&body, new, &to));
    match greeted.filter(|_| !says_an_address(&prompt)) {
        Some(new) => (new, body),
        None => (to, body),
    }
}

/// The same, for the screen: what the message does, and the address the waiting email (`goes_to`; None for WhatsApp)
/// goes to from now on. "to_themselves" with no address: none of theirs is connected.
#[tauri::command(async)]
pub fn card_reply(prompt: String, goes_to: Option<String>, state: tauri::State<'_, crate::commands::AppState>) -> (&'static str, Option<String>) {
    let addresses = crate::mail_agent::addresses_in(&prompt);
    let new = goes_to.as_deref().and_then(|goes_to| another_address(&addresses, goes_to).map(|to| (goes_to, to)));
    if let Some((goes_to, to)) = new {
        // First the copy: "send it to Ana the same way" sounds like both, and moved, the email no longer goes to the first.
        if copies_it(&prompt) {
            return ("copy_to", Some(to));
        }
        if let Some(to) = moves_and_changes(&prompt, goes_to) {
            return ("change", Some(to));
        }
        if moves_it(&prompt) {
            return ("to_another", Some(to));
        }
    }
    let own = state.db.lock().ok().and_then(|db| crate::commands::address_mail_is_sent_from(&db));
    match for_whom(to_the_card(&prompt), &addresses, own.as_deref()) {
        Reply::Other => ("other", None),
        Reply::Change => ("change", goes_to.and_then(|goes_to| a_change_goes_to(&prompt, &goes_to))),
        Reply::ToThemselves => ("to_themselves", own),
        Reply::Send => ("send", None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests run without the meaning model: these are the rules around it.
    #[test]
    fn the_plainest_words_are_heard_without_the_model() {
        assert_eq!(to_the_card("make it shorter"), Reply::Change);
        assert_eq!(to_the_card("Envíalo"), Reply::Send);
        assert_eq!(to_the_card("no, to me"), Reply::ToThemselves);
        assert_eq!(to_the_card("what is the capital of Peru?"), Reply::Other);
    }

    #[test]
    fn an_address_that_is_not_theirs_is_somebody_else() {
        let to = |address: &str| vec![address.to_string()];
        let own = Some("me@example.com");
        for heard in [Reply::ToThemselves, Reply::Send] {
            assert_eq!(for_whom(heard, &to("ben@example.org"), own), Reply::Other);
            assert_eq!(for_whom(heard, &to("ben@example.org"), None), Reply::Other, "no email connected");
            assert_eq!(for_whom(heard, &["me@example.com".to_string(), "ben@example.org".to_string()], own), Reply::Other);
            assert_eq!(for_whom(heard, &to("me@example.com"), Some("Me@Example.com")), heard, "their own");
            assert_eq!(for_whom(heard, &[], own), heard, "no address");
        }
        assert_eq!(for_whom(Reply::Change, &to("ben@example.org"), own), Reply::Change, "an address can be part of the text");
    }

    #[test]
    fn it_moves_to_one_new_address_or_not_at_all() {
        let typed = |list: &[&str]| list.iter().map(|a| a.to_string()).collect::<Vec<_>>();
        let goes_to = "ben@example.org";
        assert_eq!(another_address(&typed(&["eva@example.org"]), goes_to).as_deref(), Some("eva@example.org"));
        assert_eq!(another_address(&typed(&["ben@example.org", "eva@example.org"]), "Ben@example.org").as_deref(), Some("eva@example.org"), "not Ben, Eva");
        assert_eq!(another_address(&typed(&["ben@example.org"]), goes_to), None, "it goes there already");
        assert_eq!(another_address(&typed(&["eva@example.org", "leo@example.org"]), goes_to), None, "which of the two?");
        assert_eq!(another_address(&[], goes_to), None);
        assert!(!moves_it("no, to eva@example.org"), "never guessed without the meaning model");
        assert!(!copies_it("the same to eva@example.org"));
        assert_eq!(moves_and_changes("no, to eva@example.org, and shorter", goes_to), None);
        assert_eq!(a_change_goes_to("shorter, to eva@example.org", goes_to), None);
    }

    #[test]
    fn the_words_after_a_name_are_read_alone() {
        assert_eq!(after_the_name("now Hugo's, but shorter", "hugo"), "but shorter");
        assert_eq!(after_the_name("d'abord celui d'Emma", "emma"), "");
        assert_eq!(after_the_name("the shorter one", "hugo"), "");
        assert!(!changes_theirs("now Hugo's, but shorter", "hugo"), "never guessed without the meaning model");
    }

    #[test]
    fn the_words_after_the_address_are_read_alone() {
        assert_eq!(around_the_address("no, to eva@example.org, and make it shorter!"), ("no, to eva@example.org", "and make it shorter"));
        assert_eq!(around_the_address("not ben@example.org, eva@example.org"), ("not ben@example.org, eva@example.org", ""));
        assert_eq!(around_the_address("mejor a eva@example.org. y en inglés"), ("mejor a eva@example.org", "y en inglés"));
        assert_eq!(around_the_address("send it"), ("send it", ""));
    }

    #[test]
    fn a_changed_email_goes_to_whom_it_greets() {
        let card = |prompt: &str, body: &str, from: Option<&str>| changed_card(prompt.into(), body.into(), if from.is_some() { "eva@example.org" } else { "ben@example.org" }.into(), from.map(String::from));
        let ask = "shorter, and send it to eva@example.org instead";
        assert_eq!(card(ask, "Hi Eva,\n\nIt is free.", None).0, "eva@example.org");
        assert_eq!(card(ask, "Hi Ben,\n\nIt is free.", None).0, "ben@example.org");
        assert_eq!(card(ask, "Hi Eva,\n\nWrite to eva@example.org.", None).0, "ben@example.org", "it is said in the text");
        assert_eq!(card("shorter", "Hi Eva,\n\nIt is free.", None).0, "ben@example.org", "no address typed");
        assert_eq!(card(ask, "Hi Ben,\n\nIt is free.", Some("ben@example.org")), ("eva@example.org".into(), "Hi,\n\nIt is free.".into()));
    }

    #[test]
    fn a_long_message_is_no_word_about_the_card() {
        assert_eq!(to_the_card(&"make it shorter ".repeat(12)), Reply::Other);
    }

    #[test]
    fn an_unsure_vector_is_left_to_the_engine() {
        // Nothing but the biases: no reply is likely enough to act on.
        let empty = from(&[0.0; 768]);
        assert!(matches!(empty, Reply::Other), "{empty:?}");
    }

    #[test]
    fn short_register_switches_edit_the_waiting_card() {
        assert_eq!(to_the_card("trátalo de usted por favor"), Reply::Change);
        assert_eq!(to_the_card("posa-ho de vostè"), Reply::Change);
        assert_eq!(to_the_card("make it more formal"), Reply::Change);
        assert_eq!(to_the_card("can you explain the difference between formal and informal pronouns in Spanish?"), Reply::Other);
    }
}
