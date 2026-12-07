//! Minimal Hyprland IPC client.
//!
//! woomer asks Hyprland two optional questions: which monitor is focused and
//! where the cursor is. Both replies are read as untyped JSON and only the
//! fields actually used are looked at, so a Hyprland release that adds, drops
//! or reshapes unrelated fields cannot break the lookup. (The strictly typed
//! `hyprland` crate did exactly that: Hyprland 0.57 stopped sending
//! `specialWorkspace.id`, the whole `monitors` reply failed to deserialize and
//! woomer silently lost its monitor data.)
//!
//! Everything here is best-effort: on another compositor, or if the socket is
//! unreachable, the callers fall back to Wayland-only behaviour.

use std::{
    env,
    io::{Read, Write},
    os::unix::net::UnixStream,
    path::PathBuf,
    time::Duration,
};

use serde_json::Value;

// A healthy compositor answers in well under a millisecond; this only bounds
// how long startup can hang on a stuck one.
const IPC_TIMEOUT: Duration = Duration::from_millis(500);

/// Name of the monitor Hyprland currently has focused.
pub fn focused_monitor() -> Option<String> {
    parse_focused_monitor(&request("monitors")?)
}

/// Cursor position in Hyprland's global logical coordinate space.
pub fn cursor_position() -> Option<(i32, i32)> {
    parse_cursor_position(&request("cursorpos")?)
}

fn parse_focused_monitor(monitors: &Value) -> Option<String> {
    monitors
        .as_array()?
        .iter()
        .find(|monitor| monitor.get("focused").and_then(Value::as_bool) == Some(true))?
        .get("name")?
        .as_str()
        .map(str::to_owned)
}

fn parse_cursor_position(position: &Value) -> Option<(i32, i32)> {
    // Read as floats so a fractional position would still parse.
    let coordinate = |key: &str| Some(position.get(key)?.as_f64()?.round() as i32);
    Some((coordinate("x")?, coordinate("y")?))
}

/// Candidate request-socket paths, newest layout first.
fn socket_paths(signature: &str, runtime_dir: Option<&str>) -> Vec<PathBuf> {
    let socket_in = |base: PathBuf| base.join("hypr").join(signature).join(".socket.sock");

    let mut paths = Vec::new();
    // Hyprland 0.40 and later.
    if let Some(runtime_dir) = runtime_dir {
        paths.push(socket_in(PathBuf::from(runtime_dir)));
    }
    // Earlier releases kept the sockets under /tmp.
    paths.push(socket_in(PathBuf::from("/tmp")));
    paths
}

/// Run one `hyprctl -j`-style query. Returns `None` silently when not running
/// under Hyprland, and with a warning when Hyprland is there but the query
/// fails — a silent failure here is what hid the 0.57 breakage.
fn request(command: &str) -> Option<Value> {
    // An empty variable means "unset": it must not turn into a query against
    // `hypr//.socket.sock` or a socket path relative to the working directory.
    let non_empty = |name: &str| env::var(name).ok().filter(|value| !value.is_empty());
    let signature = non_empty("HYPRLAND_INSTANCE_SIGNATURE")?;
    let runtime_dir = non_empty("XDG_RUNTIME_DIR");

    let result = socket_paths(&signature, runtime_dir.as_deref())
        .into_iter()
        .find_map(|path| UnixStream::connect(path).ok())
        .ok_or_else(|| "could not connect to the IPC socket".to_string())
        .and_then(|stream| query(stream, command));

    match result {
        Ok(value) => Some(value),
        Err(error) => {
            eprintln!("warning: Hyprland '{command}' query failed: {error}");
            None
        }
    }
}

fn query(mut stream: UnixStream, command: &str) -> Result<Value, String> {
    let io_error = |error: std::io::Error| error.to_string();

    stream
        .set_read_timeout(Some(IPC_TIMEOUT))
        .map_err(io_error)?;
    stream
        .set_write_timeout(Some(IPC_TIMEOUT))
        .map_err(io_error)?;
    // The `j/` prefix selects JSON output; Hyprland closes the connection
    // after replying, so reading to EOF yields the whole reply.
    stream
        .write_all(format!("j/{command}").as_bytes())
        .map_err(io_error)?;
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply).map_err(io_error)?;

    serde_json::from_slice(&reply).map_err(|error| format!("unparseable reply: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &str) -> Value {
        serde_json::from_str(text).expect("test JSON is valid")
    }

    // Trimmed from a real Hyprland 0.57.2 reply: `specialWorkspace` has no
    // `id`, and workspaces carry the newer `address`/`type` fields.
    const MONITORS_0_57: &str = r#"[
        {
            "id": 0, "name": "HDMI-A-1", "width": 1920, "height": 1200,
            "activeWorkspace": {"address": "7", "id": 7, "type": "normal", "name": "7"},
            "specialWorkspace": {"address": "", "type": "", "name": ""},
            "reserved": [0, 25, 0, 0], "scale": 1, "transform": 0, "focused": false,
            "solitaryBlockedBy": ["WINDOWED", "CANDIDATE"]
        },
        {
            "id": 1, "name": "DP-1", "width": 3840, "height": 2560,
            "activeWorkspace": {"address": "1", "id": 1, "type": "normal", "name": "1"},
            "specialWorkspace": {"address": "", "type": "", "name": ""},
            "reserved": [0, 25, 0, 0], "scale": 2, "transform": 0, "focused": true
        }
    ]"#;

    // The shape older releases sent, which the typed crate was written for.
    const MONITORS_OLD: &str = r#"[
        {
            "id": 0, "name": "eDP-1", "description": "", "width": 1920, "height": 1080,
            "refreshRate": 60.0, "x": 0, "y": 0,
            "activeWorkspace": {"id": 1, "name": "1"},
            "specialWorkspace": {"id": 0, "name": ""},
            "reserved": [0, 0, 0, 0], "scale": 1.5, "transform": 0, "focused": true,
            "dpmsStatus": true, "vrr": false
        }
    ]"#;

    #[test]
    fn finds_focused_monitor_in_hyprland_0_57_reply() {
        assert_eq!(
            parse_focused_monitor(&json(MONITORS_0_57)).as_deref(),
            Some("DP-1")
        );
    }

    #[test]
    fn finds_focused_monitor_in_old_hyprland_reply() {
        assert_eq!(
            parse_focused_monitor(&json(MONITORS_OLD)).as_deref(),
            Some("eDP-1")
        );
    }

    #[test]
    fn no_focused_monitor_yields_none() {
        assert_eq!(
            parse_focused_monitor(&json(r#"[{"name": "DP-1", "focused": false}]"#)),
            None
        );
        assert_eq!(parse_focused_monitor(&json("[]")), None);
        assert_eq!(parse_focused_monitor(&json(r#"{"error": "nope"}"#)), None);
    }

    #[test]
    fn parses_cursor_position() {
        assert_eq!(
            parse_cursor_position(&json(r#"{"x": 2020, "y": 730}"#)),
            Some((2020, 730))
        );
        assert_eq!(
            parse_cursor_position(&json(r#"{"x": -12.6, "y": 0.4}"#)),
            Some((-13, 0))
        );
        assert_eq!(parse_cursor_position(&json(r#"{"x": 1}"#)), None);
    }

    /// Answer one request the way Hyprland does: read it, reply, hang up.
    fn serve(mut server: UnixStream, reply: &'static [u8]) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut request = [0u8; 64];
            let length = server.read(&mut request).expect("request is readable");
            // Two writes, so the client has to keep reading until EOF.
            let (head, tail) = reply.split_at(reply.len() / 2);
            server.write_all(head).expect("reply is writable");
            server.write_all(tail).expect("reply is writable");
            request[..length].to_vec()
        })
    }

    #[test]
    fn query_sends_a_json_request_and_reads_the_reply_to_eof() {
        let (client, server) = UnixStream::pair().expect("socket pair");
        let server = serve(server, br#"[{"name": "DP-1", "focused": true}]"#);

        let reply = query(client, "monitors").expect("query succeeds");

        assert_eq!(server.join().expect("server thread"), b"j/monitors");
        assert_eq!(parse_focused_monitor(&reply).as_deref(), Some("DP-1"));
    }

    #[test]
    fn query_reports_an_unparseable_reply() {
        let (client, server) = UnixStream::pair().expect("socket pair");
        let server = serve(server, b"unknown request");

        let error = query(client, "monitors").expect_err("reply is not JSON");

        server.join().expect("server thread");
        assert!(error.starts_with("unparseable reply"), "{error}");
    }

    #[test]
    fn query_reports_a_closed_connection() {
        let (client, server) = UnixStream::pair().expect("socket pair");
        drop(server);

        assert!(query(client, "monitors").is_err());
    }

    #[test]
    fn tries_runtime_dir_socket_before_legacy_tmp_socket() {
        assert_eq!(
            socket_paths("sig", Some("/run/user/1000")),
            [
                PathBuf::from("/run/user/1000/hypr/sig/.socket.sock"),
                PathBuf::from("/tmp/hypr/sig/.socket.sock"),
            ]
        );
        assert_eq!(
            socket_paths("sig", None),
            [PathBuf::from("/tmp/hypr/sig/.socket.sock")]
        );
    }
}
