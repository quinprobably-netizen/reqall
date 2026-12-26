//! The hive's web tools: search through SearXNG, and web pages reduced to readable text.
//!
//! A page fetch is steered by whatever a small model read last, so it must never reach
//! inward: not the hive's own machine, not the LAN, not cloud metadata. Every address a
//! fetch connects to passes the [`Guard`], which runs inside ureq's resolver, so the address
//! checked is the address connected to (no window for DNS rebinding). Redirects are followed
//! here, one hop at a time, and each hop is checked again.
//!
//! With a `socks5h://` proxy (Tor), names are resolved by the proxy and never locally. The
//! hive then cannot see where a name leads, so literal addresses and local names are refused
//! before the proxy is asked, and the rest is up to the proxy (Tor exits refuse private
//! addresses, and those would be the exit's network, not the hive's).

use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use ego_tree::iter::Edge;
use html5ever::driver::{self, ParseOpts};
use html5ever::tendril::TendrilSink;
use reqall_core::estimate_tokens;
use scraper::node::Element;
use scraper::{ElementRef, Html, HtmlTreeSink, Node, Selector};
use serde::{Deserialize, Serialize};
use ureq::config::Config;
use ureq::http::{Response, Uri, header};
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};
use ureq::{Agent, Body, Proxy};
use url::{Host, Url};

/// The whole of one search or page read, redirects included.
pub const TIMEOUT: Duration = Duration::from_secs(15);
/// The most a page (or a SearXNG answer) may send.
pub const MAX_BODY_BYTES: u64 = 2 * 1024 * 1024;
/// Redirects followed before a page read gives up.
pub const MAX_REDIRECTS: usize = 5;
/// The most search hits one `search` returns, whatever the client asks.
pub const MAX_HITS: usize = 10;
/// The most tokens of page text one `read_page` returns, whatever the client asks.
pub const MAX_PAGE_TOKENS: usize = 6_000;
/// Ends a page's text when the cap cut it.
pub const CUT_MARK: &str = "\n[cut: the page goes on]";
/// A page title is clipped to this many characters.
const MAX_TITLE_CHARS: usize = 300;
/// A search snippet is clipped to this many characters (engine results are attacker text).
const MAX_SNIPPET_CHARS: usize = 300;
/// How much of a page is parsed between two looks at the clock.
const PIECE_BYTES: usize = 4096;
/// A common browser's (Tor Browser's), so the hive does not stand out.
const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; rv:128.0) Gecko/20100101 Firefox/128.0";

/// One search result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// A page reduced to plain text (no tags) and capped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Page {
    /// Where the page was read from, after redirects.
    pub url: String,
    pub title: String,
    /// Ends with [`CUT_MARK`] when `truncated`.
    pub text: String,
    pub truncated: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum WebError {
    /// The target is not on the public internet, not http(s), or redirected too often.
    #[error("refused: {0}")]
    Refused(String),
    #[error("not a text page: {0}")]
    NotText(String),
    #[error("page larger than {} MiB", MAX_BODY_BYTES >> 20)]
    TooLarge,
    #[error("the site answered HTTP {0}")]
    Status(u16),
    #[error("fetch failed: {0}")]
    Fetch(String),
    #[error("search failed: {0}")]
    Search(String),
    /// The hive's own settings are unusable (reported at startup).
    #[error("web settings: {0}")]
    Settings(String),
}

/// The web tools: one client for SearXNG and one, guarded, for pages.
pub struct Web {
    searxng: Url,
    /// Talks to SearXNG only, which the owner configured (usually on localhost).
    search_http: Agent,
    /// Fetches pages; its resolver is the guard.
    http: Agent,
    guard: Guard,
    /// A proxy is set but SearXNG is on loopback, so search does not go through it.
    search_bypasses_proxy: bool,
}

impl Web {
    /// `proxy`, when given, must be `socks5h://host:port`: both search and page reads then go
    /// through it, except a SearXNG on loopback, which Tor could not reach (point SearXNG's
    /// own outgoing proxy at Tor for its engine queries).
    pub fn new(searxng: &str, proxy: Option<&str>) -> Result<Web, WebError> {
        Web::build(searxng, proxy, Guard::default())
    }

    /// As [`Web::new`], but page reads may also reach these ports on loopback (the tests'
    /// fake sites). Test builds only: a release build has no way to reach loopback.
    #[cfg(test)]
    fn allowing(searxng: &str, proxy: Option<&str>, ports: &[u16]) -> Result<Web, WebError> {
        let guard = Guard {
            loopback_ports: ports.to_vec(),
            ..Guard::default()
        };
        Web::build(searxng, proxy, guard)
    }

    fn build(searxng: &str, proxy: Option<&str>, mut guard: Guard) -> Result<Web, WebError> {
        let base = Url::parse(searxng)
            .map_err(|e| WebError::Settings(format!("SearXNG URL {searxng:?}: {e}")))?;
        if !matches!(base.scheme(), "http" | "https") || base.cannot_be_a_base() {
            return Err(WebError::Settings(format!(
                "SearXNG URL {searxng:?} is not an http(s) URL"
            )));
        }
        let proxy = proxy.map(socks5h).transpose()?;
        guard.proxy = proxy.as_ref().map(|p| authority(p.uri()));
        let search_bypasses_proxy = proxy.is_some() && on_loopback(&base);
        let search_proxy = if search_bypasses_proxy {
            None
        } else {
            proxy.clone()
        };
        Ok(Web {
            searxng: base,
            search_http: Agent::new_with_config(config(search_proxy)),
            http: Agent::with_parts(config(proxy), DefaultConnector::default(), guard.clone()),
            guard,
            search_bypasses_proxy,
        })
    }

    /// What the owner must know at startup about where traffic goes, if anything: with a
    /// proxy and SearXNG on loopback, only page reads use the proxy.
    pub fn startup_notice(&self) -> Option<String> {
        self.search_bypasses_proxy.then(|| {
            "--proxy routes page reads through Tor; search goes to SearXNG on loopback, so \
             search privacy depends on SearXNG's own outgoing proxy setting"
                .to_string()
        })
    }

    /// Searches SearXNG; at most `max` hits (and never more than [`MAX_HITS`]).
    pub fn search(&self, q: &str, max: usize) -> Result<Vec<SearchHit>, WebError> {
        let max = max.min(MAX_HITS);
        let mut url = self.searxng.clone();
        url.path_segments_mut()
            .map_err(|()| WebError::Settings("SearXNG URL cannot take a path".into()))?
            .pop_if_empty()
            .push("search");
        url.query_pairs_mut()
            .clear()
            .append_pair("q", q)
            .append_pair("format", "json");
        let failed = |e: WebError| WebError::Search(e.to_string());
        let mut response = self
            .search_http
            .get(url.as_str())
            .call()
            .map_err(|e| failed(fetch_error(e)))?;
        let status = response.status();
        if !status.is_success() {
            return Err(WebError::Search(format!(
                "SearXNG answered HTTP {}",
                status.as_u16()
            )));
        }
        let body = read_body(&mut response).map_err(failed)?;
        let reply: SearxReply = serde_json::from_slice(&body)
            .map_err(|e| WebError::Search(format!("SearXNG sent unreadable JSON: {e}")))?;
        Ok(reply
            .results
            .into_iter()
            .filter_map(|r| {
                let url = r.url.filter(|u| !u.is_empty())?;
                Some(SearchHit {
                    title: clip(
                        &one_line(r.title.as_deref().unwrap_or_default()),
                        MAX_TITLE_CHARS,
                    ),
                    url,
                    snippet: clip(
                        &one_line(r.content.as_deref().unwrap_or_default()),
                        MAX_SNIPPET_CHARS,
                    ),
                })
            })
            .take(max)
            .collect())
    }

    /// Reads a page and reduces it to text of at most `cap_tokens` tokens (and never more than
    /// [`MAX_PAGE_TOKENS`]).
    pub fn read_page(&self, url: &str, cap_tokens: usize) -> Result<Page, WebError> {
        let cap = cap_tokens.min(MAX_PAGE_TOKENS);
        let mut url =
            Url::parse(url).map_err(|e| WebError::Refused(format!("{url:?} is not a URL: {e}")))?;
        let deadline = Instant::now() + TIMEOUT;
        let mut redirects = 0;
        loop {
            self.guard.check(&url, &[])?;
            let mut response = self.get(&url, deadline)?;
            let status = response.status();
            if status.is_redirection()
                && let Some(location) = response.headers().get(header::LOCATION)
            {
                if redirects == MAX_REDIRECTS {
                    return Err(WebError::Refused(format!(
                        "more than {MAX_REDIRECTS} redirects"
                    )));
                }
                let location = location
                    .to_str()
                    .map_err(|_| WebError::Fetch("unreadable redirect".into()))?;
                url = url
                    .join(location)
                    .map_err(|e| WebError::Refused(format!("bad redirect {location:?}: {e}")))?;
                redirects += 1;
                continue;
            }
            if !status.is_success() {
                return Err(WebError::Status(status.as_u16()));
            }
            let html = match media_type(&response).as_deref() {
                Some("text/html") => true,
                Some("text/plain") => false,
                Some(other) => return Err(WebError::NotText(other.to_string())),
                None => return Err(WebError::NotText("no content type".into())),
            };
            let body = read_body(&mut response)?;
            let raw = String::from_utf8_lossy(&body);
            let (title, text) = if html {
                readable(&raw, deadline)?
            } else {
                (String::new(), tidy(&raw))
            };
            let (text, truncated) = cap_text(&text, cap);
            return Ok(Page {
                url: url.to_string(),
                title,
                text,
                truncated,
            });
        }
    }

    /// One request, no redirects followed, within what is left of `deadline`. The resolver
    /// refuses an inward address; it is the caller's job to check the URL itself first.
    fn get(&self, url: &Url, deadline: Instant) -> Result<Response<Body>, WebError> {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(timed_out());
        }
        self.http
            .get(url.as_str())
            .config()
            .timeout_global(Some(left))
            .build()
            .call()
            .map_err(fetch_error)
    }
}

#[derive(Deserialize)]
struct SearxReply {
    #[serde(default)]
    results: Vec<SearxResult>,
}

#[derive(Deserialize)]
struct SearxResult {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

/// Is `url` allowed to be fetched, given the addresses its host resolved to? Only http(s)
/// to a public name or address, with no userinfo, and only when every resolved address is
/// public.
pub fn check_target(url: &str, resolved: &[IpAddr]) -> Result<(), WebError> {
    let url =
        Url::parse(url).map_err(|e| WebError::Refused(format!("{url:?} is not a URL: {e}")))?;
    Guard::default().check(&url, resolved)
}

/// The inward-address check, used both on URLs and inside the page client's resolver.
#[derive(Debug, Clone, Default)]
struct Guard {
    /// The configured proxy's authority: the client may connect to it wherever it is.
    proxy: Option<String>,
    /// Loopback ports the tests' fakes listen on.
    #[cfg(test)]
    loopback_ports: Vec<u16>,
}

impl Guard {
    fn allows(&self, addr: SocketAddr) -> bool {
        #[cfg(test)]
        if addr.ip().is_loopback() && self.loopback_ports.contains(&addr.port()) {
            return true;
        }
        !is_inward(addr.ip())
    }

    fn check(&self, url: &Url, resolved: &[IpAddr]) -> Result<(), WebError> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(WebError::Refused(format!(
                "{}: only http and https pages are read",
                url.scheme()
            )));
        }
        // The HTTP client would send userinfo to the site as Basic auth: a channel for notes.
        if !url.username().is_empty() || url.password().is_some() {
            return Err(WebError::Refused(
                "URLs with a user name or password are not read".into(),
            ));
        }
        let port = url.port_or_known_default().unwrap_or(0);
        let literal = match url.host() {
            None => return Err(WebError::Refused("no host".into())),
            Some(Host::Domain(name)) if is_local_name(name) => {
                return Err(WebError::Refused(format!("{name} is a local name")));
            }
            Some(Host::Domain(_)) => None,
            Some(Host::Ipv4(ip)) => Some(IpAddr::V4(ip)),
            Some(Host::Ipv6(ip)) => Some(IpAddr::V6(ip)),
        };
        match literal
            .iter()
            .chain(resolved)
            .find(|ip| !self.allows(SocketAddr::new(**ip, port)))
        {
            Some(ip) => Err(WebError::Refused(Inward(*ip).to_string())),
            None => Ok(()),
        }
    }

    fn is_proxy(&self, uri: &Uri) -> bool {
        uri.scheme_str().is_some_and(|s| s.starts_with("socks"))
            && self.proxy.as_deref() == Some(authority(uri).as_str())
    }
}

impl Resolver for Guard {
    fn resolve(
        &self,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let addrs = DefaultResolver::default().resolve(uri, config, timeout)?;
        // The proxy the owner configured (Tor on localhost) is the one inward address allowed.
        if self.is_proxy(uri) {
            return Ok(addrs);
        }
        if let Some(bad) = addrs.iter().find(|a| !self.allows(**a)) {
            return Err(ureq::Error::Io(io::Error::new(
                io::ErrorKind::PermissionDenied,
                Inward(bad.ip()),
            )));
        }
        Ok(addrs)
    }
}

/// A refusal raised inside the resolver, recognised again in [`fetch_error`].
#[derive(Debug, thiserror::Error)]
#[error("{0} is not on the public internet")]
struct Inward(IpAddr);

/// Loopback, private, link-local, shared (CGNAT), multicast, broadcast, documentation,
/// benchmarking and reserved addresses: anything that is not the public internet.
fn is_inward(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => inward_v4(v4),
        IpAddr::V6(v6) => inward_v6(v6),
    }
}

fn inward_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    a == 0 // "this network", 0.0.0.0 included
        || a == 10
        || a == 127
        || (a == 100 && (64..128).contains(&b)) // shared address space (CGNAT)
        || (a == 169 && b == 254) // link-local, cloud metadata
        || (a == 172 && (16..32).contains(&b))
        || (a == 192 && b == 0 && c == 0) // IETF protocol assignments
        || (a == 192 && b == 0 && c == 2) // documentation
        || (a == 192 && b == 88 && c == 99) // 6to4 relay anycast
        || (a == 192 && b == 168)
        || (a == 198 && (b == 18 || b == 19)) // benchmarking
        || (a == 198 && b == 51 && c == 100) // documentation
        || (a == 203 && b == 0 && c == 113) // documentation
        || a >= 224 // multicast, reserved, broadcast
}

fn inward_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return inward_v4(v4);
    }
    let s = ip.segments();
    // Only global unicast (2000::/3) is public. Outside it: ::, ::1, IPv4-compatible,
    // NAT64, discard, unique local, link-local, site-local and multicast.
    if s[0] & 0xe000 != 0x2000 {
        return true;
    }
    match s[0] {
        // 2001::/23 (IETF protocol assignments: Teredo, benchmarking, ORCHID) and
        // 2001:db8::/32 (documentation).
        0x2001 => s[1] < 0x0200 || s[1] == 0x0db8,
        // 6to4 carries an IPv4 address.
        0x2002 => inward_v4(Ipv4Addr::new(
            (s[1] >> 8) as u8,
            s[1] as u8,
            (s[2] >> 8) as u8,
            s[2] as u8,
        )),
        // 3fff::/20 (documentation).
        0x3fff => s[1] < 0x1000,
        _ => false,
    }
}

/// Names that only mean something on this machine or this network.
fn is_local_name(name: &str) -> bool {
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    const LOCAL: [&str; 9] = [
        "localhost",
        "local",
        "lan",
        "home",
        "internal",
        "intranet",
        "corp",
        "localdomain",
        "home.arpa",
    ];
    // A single label ("router", "localhost") is never a public site.
    !name.contains('.')
        || LOCAL.iter().any(|suffix| {
            name.strip_suffix(suffix)
                .is_some_and(|rest| rest.ends_with('.'))
        })
}

fn on_loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(name)) => name.trim_end_matches('.').eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        None => false,
    }
}

/// Only `socks5h://`: a proxy that resolves names itself, so no lookup leaks around Tor.
fn socks5h(proxy: &str) -> Result<Proxy, WebError> {
    let bad = || {
        WebError::Settings(format!(
            "proxy {proxy:?}: must be socks5h://host:port (names resolved by the proxy)"
        ))
    };
    if !proxy
        .get(..10)
        .is_some_and(|p| p.eq_ignore_ascii_case("socks5h://"))
    {
        return Err(bad());
    }
    let parsed = Proxy::new(proxy).map_err(|_| bad())?;
    if parsed.resolve_target() {
        return Err(bad());
    }
    Ok(parsed)
}

fn authority(uri: &Uri) -> String {
    uri.authority()
        .map(|a| a.as_str().to_ascii_lowercase())
        .unwrap_or_default()
}

fn config(proxy: Option<Proxy>) -> Config {
    Agent::config_builder()
        .timeout_global(Some(TIMEOUT))
        // Redirects are followed by hand, so each hop is checked.
        .max_redirects(0)
        .http_status_as_error(false)
        // Explicitly: never pick up a proxy from the environment.
        .proxy(proxy)
        .user_agent(USER_AGENT)
        .build()
}

fn timed_out() -> WebError {
    WebError::Fetch(format!("timed out after {}s", TIMEOUT.as_secs()))
}

fn fetch_error(e: ureq::Error) -> WebError {
    match e {
        ureq::Error::Io(io) => match io.get_ref().and_then(|i| i.downcast_ref::<Inward>()) {
            Some(inward) => WebError::Refused(inward.to_string()),
            None => WebError::Fetch(io.to_string()),
        },
        ureq::Error::BodyExceedsLimit(_) => WebError::TooLarge,
        e => WebError::Fetch(e.to_string()),
    }
}

/// The body, refused past [`MAX_BODY_BYTES`] whether or not the size was declared.
fn read_body(response: &mut Response<Body>) -> Result<Vec<u8>, WebError> {
    if response
        .body()
        .content_length()
        .is_some_and(|n| n > MAX_BODY_BYTES)
    {
        return Err(WebError::TooLarge);
    }
    response
        .body_mut()
        .with_config()
        .limit(MAX_BODY_BYTES)
        .read_to_vec()
        .map_err(fetch_error)
}

/// `text/html` from `Text/HTML; charset=utf-8`.
fn media_type(response: &Response<Body>) -> Option<String> {
    let value = response
        .headers()
        .get(header::CONTENT_TYPE)?
        .to_str()
        .ok()?;
    let media = value.split(';').next()?.trim().to_ascii_lowercase();
    (!media.is_empty()).then_some(media)
}

static TITLE: LazyLock<Selector> = LazyLock::new(|| selector("title"));
static ARTICLE: LazyLock<Selector> = LazyLock::new(|| selector("article"));
static MAIN: LazyLock<Selector> = LazyLock::new(|| selector("main, [role=main]"));
static BODY: LazyLock<Selector> = LazyLock::new(|| selector("body"));

fn selector(css: &str) -> Selector {
    Selector::parse(css).unwrap_or_else(|e| panic!("bad built-in selector {css:?}: {e}"))
}

/// Never text: code, styling, embedded media, controls and site chrome.
const SKIPPED: [&str; 21] = [
    "head", "script", "style", "noscript", "template", "svg", "math", "iframe", "object", "embed",
    "canvas", "video", "audio", "nav", "aside", "form", "button", "select", "textarea", "dialog",
    "menu",
];

/// Elements that start a new line.
const BLOCKS: [&str; 34] = [
    "address",
    "article",
    "blockquote",
    "br",
    "caption",
    "dd",
    "details",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "footer",
    "hr",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "summary",
    "table",
    "tbody",
    "thead",
    "tr",
    "ul",
    "body",
];

/// The page's title and readable text: the one `<article>`, else `<main>`, else the body,
/// without scripts, styles, navigation, asides, forms or (outside an article) the page's
/// header and footer.
fn readable(html: &str, deadline: Instant) -> Result<(String, String), WebError> {
    let doc = parse(html, deadline)?;
    let title = doc
        .select(&TITLE)
        .next()
        .map(|t| clip(&one_line(&t.text().collect::<String>()), MAX_TITLE_CHARS))
        .unwrap_or_default();
    let mut articles = doc.select(&ARTICLE);
    let (root, in_article) = match (articles.next(), articles.next()) {
        (Some(article), None) => (article, true),
        _ => match doc
            .select(&MAIN)
            .next()
            .or_else(|| doc.select(&BODY).next())
        {
            Some(root) => (root, false),
            None => (doc.root_element(), false),
        },
    };
    Ok((title, tidy(&text_of(root, in_article))))
}

/// Parses a page piece by piece and gives up at `deadline`. Tags that are never closed, for
/// one, make the parser walk over all of them at every new one: many minutes for a page of the
/// size allowed.
fn parse(html: &str, deadline: Instant) -> Result<Html, WebError> {
    let sink = HtmlTreeSink::new(Html::new_document());
    let mut parser = driver::parse_document(sink, ParseOpts::default());
    let mut rest = html;
    while !rest.is_empty() {
        if Instant::now() >= deadline {
            return Err(timed_out());
        }
        let (piece, after) = rest.split_at(rest.floor_char_boundary(PIECE_BYTES));
        parser.process(piece.into());
        rest = after;
    }
    Ok(parser.finish())
}

/// The text under `root`, walked without recursion (pages can nest deeply).
fn text_of(root: ElementRef<'_>, in_article: bool) -> String {
    let skipped = |e: &Element| {
        let name = e.name();
        SKIPPED.contains(&name)
            || (!in_article && matches!(name, "header" | "footer"))
            || e.attr("hidden").is_some()
            || e.attr("aria-hidden") == Some("true")
    };
    let mut out = String::new();
    // How deep inside a skipped element the walk is.
    let mut hidden = 0usize;
    for edge in root.traverse() {
        match edge {
            Edge::Open(node) => match node.value() {
                Node::Element(e) if hidden > 0 || skipped(e) => hidden += 1,
                Node::Element(e) => separate(e.name(), &mut out),
                Node::Text(t) if hidden == 0 => out.push_str(t),
                _ => {}
            },
            Edge::Close(node) => {
                if let Node::Element(e) = node.value() {
                    if hidden > 0 {
                        hidden -= 1;
                    } else {
                        separate(e.name(), &mut out);
                    }
                }
            }
        }
    }
    out
}

fn separate(element: &str, out: &mut String) {
    if BLOCKS.contains(&element) {
        out.push('\n');
    } else if matches!(element, "td" | "th") {
        out.push(' ');
    }
}

/// Whitespace collapsed within lines, control characters dropped, at most one blank line in
/// a row, no blank lines at either end.
fn tidy(text: &str) -> String {
    let mut out = String::new();
    let mut blank = false;
    for line in text.lines() {
        let line = one_line(line);
        if line.is_empty() {
            blank = !out.is_empty();
            continue;
        }
        if !out.is_empty() {
            out.push_str(if blank { "\n\n" } else { "\n" });
        }
        out.push_str(&line);
        blank = false;
    }
    out
}

/// `s` on one line: runs of whitespace become one space, control characters go.
fn one_line(s: &str) -> String {
    s.split_whitespace()
        .map(|w| w.chars().filter(|c| !c.is_control()).collect::<String>())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn clip(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((end, _)) => format!("{}…", &s[..end]),
        None => s.to_string(),
    }
}

/// `text` within `cap` tokens (as [`estimate_tokens`] counts them), cut at a word where
/// possible and marked with [`CUT_MARK`]. True when it was cut.
fn cap_text(text: &str, cap: usize) -> (String, bool) {
    if estimate_tokens(text) <= cap {
        return (text.to_string(), false);
    }
    let budget = cap.saturating_mul(4);
    let mark = CUT_MARK.chars().count();
    if budget <= mark {
        return (String::new(), true);
    }
    let kept = match text.char_indices().nth(budget - mark) {
        Some((end, _)) => &text[..end],
        None => text,
    };
    // Back off to the last word break, unless that would lose most of what was kept.
    let kept = match kept.rfind(char::is_whitespace) {
        Some(i) if i > kept.len() / 2 => &kept[..i],
        _ => kept,
    };
    (format!("{}{CUT_MARK}", kept.trim_end()), true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::estimate_tokens;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};
    use std::thread;

    type Respond = Arc<dyn Fn(&str) -> Vec<u8> + Send + Sync>;

    /// A fake server on 127.0.0.1 that answers every request with `respond(path)` and
    /// remembers what it was asked.
    struct Fake {
        port: u16,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Fake {
        fn url(&self, path: &str) -> String {
            format!("http://127.0.0.1:{}{path}", self.port)
        }
        fn seen(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }
    }

    fn fake(respond: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static) -> Fake {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let respond: Respond = Arc::new(respond);
        let log = seen.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (respond, log) = (respond.clone(), log.clone());
                thread::spawn(move || answer_http(stream, &respond, &log));
            }
        });
        Fake { port, seen }
    }

    /// Reads one request's head and writes the canned answer.
    fn answer_http(stream: TcpStream, respond: &Respond, log: &Mutex<Vec<String>>) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut first = String::new();
        if reader.read_line(&mut first).is_err() {
            return;
        }
        let mut host = String::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                break;
            }
            if let Some(h) = line.to_ascii_lowercase().strip_prefix("host:") {
                host = h.trim().to_string();
            }
        }
        let path = first.split_whitespace().nth(1).unwrap_or("/").to_string();
        log.lock().unwrap().push(format!("{host}{path}"));
        let mut stream = stream;
        // The client may hang up mid-body (oversized pages): not an error here.
        let _ = stream.write_all(&respond(&path));
    }

    fn http(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut out = format!("HTTP/1.1 {status}\r\nConnection: close\r\n");
        for (k, v) in headers {
            out.push_str(&format!("{k}: {v}\r\n"));
        }
        out.push_str("\r\n");
        let mut out = out.into_bytes();
        out.extend_from_slice(body);
        out
    }

    fn html(body: &str) -> Vec<u8> {
        http(
            "200 OK",
            &[
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", &body.len().to_string()),
            ],
            body.as_bytes(),
        )
    }

    fn redirect(to: &str) -> Vec<u8> {
        http(
            "302 Found",
            &[("Location", to), ("Content-Length", "0")],
            b"",
        )
    }

    /// A web client that may reach these fakes (and only these) on loopback.
    fn web_for(fakes: &[&Fake]) -> Web {
        let ports: Vec<u16> = fakes.iter().map(|f| f.port).collect();
        Web::allowing("http://127.0.0.1:1", None, &ports).unwrap()
    }

    const ARTICLE: &str = r#"<!doctype html><html><head><title>Fake  &amp; title</title>
<style>body { color: red }</style><script>alert("steal")</script></head>
<body><header><a href="/">Site header link</a></header>
<nav><ul><li><a href="/a">Nav link one</a></li><li>Nav link two</li></ul></nav>
<article><h1>DDR5 prices</h1><p>A 16 GB DDR4-3200 stick costs about <b>50 euros</b> today.</p>
<script>document.write("hidden")</script><p>Prices fell in November.</p></article>
<aside>Related: buy now</aside><footer>Copyright footer</footer></body></html>"#;

    #[test]
    fn refuses_inward_targets() {
        for (u, ip) in [
            ("http://127.0.0.1:8888/", "127.0.0.1"),
            ("http://192.168.0.1/", "192.168.0.1"),
            ("http://router.lan/", "10.0.0.1"),
            ("http://x/", "169.254.169.254"),
            ("http://x/", "100.64.0.1"),
            ("http://[::1]/", "::1"),
            ("http://x/", "fd00::1"),
        ] {
            assert!(check_target(u, &[ip.parse().unwrap()]).is_err(), "{u} {ip}");
        }
        assert!(check_target("file:///etc/passwd", &[]).is_err());
        assert!(check_target("https://example.com/", &["93.184.215.14".parse().unwrap()]).is_ok());
    }

    #[test]
    fn refuses_every_other_inward_or_unroutable_address() {
        for ip in [
            "::ffff:127.0.0.1",
            "::ffff:10.1.2.3",
            "0.0.0.0",
            "0.1.2.3",
            "::",
            "255.255.255.255",
            "172.16.5.4",
            "172.31.255.255",
            "192.0.2.1",
            "198.51.100.7",
            "203.0.113.9",
            "198.18.0.1",
            "192.0.0.170",
            "224.0.0.1",
            "239.255.255.250",
            "240.0.0.1",
            "fe80::1",
            "fec0::1",
            "fc00::1",
            "ff02::1",
            "2001:db8::1",
            "64:ff9b::7f00:1",
            "::127.0.0.1",
            "2002:7f00:1::1",
            "2002:c0a8:1::1",
        ] {
            let ip: IpAddr = ip.parse().unwrap();
            assert!(
                check_target("https://example.com/", &[ip]).is_err(),
                "{ip} should be refused"
            );
        }
        // One inward address among public ones is enough to refuse.
        let mixed: Vec<IpAddr> = vec![
            "93.184.215.14".parse().unwrap(),
            "10.0.0.1".parse().unwrap(),
        ];
        assert!(check_target("https://example.com/", &mixed).is_err());
        for ip in [
            "93.184.215.14",
            "172.32.0.1",
            "::ffff:93.184.215.14",
            "2606:2800:21f:cb07:6820:80da:af6b:8b2c",
            "2002:5db8:d70e::1",
        ] {
            let ip: IpAddr = ip.parse().unwrap();
            assert!(
                check_target("https://example.com/", &[ip]).is_ok(),
                "{ip} is public"
            );
        }
    }

    #[test]
    fn refuses_bad_schemes_local_names_and_literal_inward_hosts() {
        for u in [
            "ftp://example.com/",
            "gopher://example.com/",
            "data:text/html,hi",
            "javascript:alert(1)",
            "not a url",
            "http://localhost/",
            "http://LOCALHOST./",
            "http://api.localhost/",
            "http://printer.local/",
            "http://nas.lan/",
            "http://metadata.google.internal/",
            "http://box.home.arpa/",
            "http://router/",
            "http://2130706433/",
            "http://0x7f.0.0.1/",
            "http://0/",
            "http://[::ffff:127.0.0.1]/",
            "http://[fe80::1]/",
        ] {
            assert!(check_target(u, &[]).is_err(), "{u} should be refused");
        }
        assert!(check_target("http://example.com:8080/x?y#z", &[]).is_ok());
    }

    #[test]
    fn refuses_urls_with_userinfo() {
        // ureq would send userinfo to the site as a Basic auth header: a way to carry notes
        // out to a host the caller was allowed to read.
        for u in [
            "https://notes:x@example.com/page",
            "https://notes@example.com/page",
            "https://:x@example.com/page",
            "http://a%20b:c@example.com/",
        ] {
            let e = check_target(u, &[]).unwrap_err();
            assert!(matches!(e, WebError::Refused(_)), "{u}: {e:?}");
        }
    }

    #[test]
    fn read_page_and_redirects_refuse_userinfo_before_connecting() {
        let site = fake(|_| html("<p>fine</p>"));
        let web = web_for(&[&site]);
        let with_user = site.url("/").replace("http://", "http://notes:x@");
        let e = web.read_page(&with_user, 100).unwrap_err();
        assert!(matches!(e, WebError::Refused(_)), "{e:?}");
        assert!(site.seen().is_empty(), "the site was reached");

        let target = site.url("/end").replace("http://", "http://notes@");
        let hop = fake(move |_| redirect(&target));
        let e = web_for(&[&site, &hop])
            .read_page(&hop.url("/"), 100)
            .unwrap_err();
        assert!(matches!(e, WebError::Refused(_)), "{e:?}");
        assert!(site.seen().is_empty(), "the redirect target was reached");
    }

    #[test]
    fn redirect_to_localhost_is_refused() {
        let inward = fake(|_| html("<p>secret admin page</p>"));
        let target = inward.url("/");
        let site = fake(move |_| redirect(&target));
        let e = web_for(&[&site])
            .read_page(&site.url("/"), 100)
            .unwrap_err();
        assert!(matches!(e, WebError::Refused(_)), "{e:?}");
        assert!(inward.seen().is_empty(), "the inward service was reached");

        let by_name = format!("http://localhost:{}/", inward.port);
        let site = fake(move |_| redirect(&by_name));
        let e = web_for(&[&site])
            .read_page(&site.url("/"), 100)
            .unwrap_err();
        assert!(matches!(e, WebError::Refused(_)), "{e:?}");
        assert!(inward.seen().is_empty(), "the inward service was reached");
    }

    #[test]
    fn the_address_connected_to_is_checked_in_the_resolver() {
        // Bypass the URL pre-check: a name that resolves inward is stopped by the resolver.
        let inward = fake(|_| html("<p>secret</p>"));
        let allowed = fake(|_| html("<p>fine</p>"));
        let web = web_for(&[&allowed]);
        let get = |port: u16| {
            let url = Url::parse(&format!("http://localhost:{port}/")).unwrap();
            web.get(&url, Instant::now() + TIMEOUT)
        };
        let e = get(inward.port).unwrap_err();
        assert!(matches!(e, WebError::Refused(_)), "{e:?}");
        assert!(inward.seen().is_empty(), "the inward service was reached");
        // The same path reaches the fake the test allows.
        get(allowed.port).unwrap();
        assert_eq!(allowed.seen().len(), 1);
    }

    #[test]
    fn redirects_are_followed_by_hand_up_to_five() {
        let site = fake(|path| {
            let n: u32 = path.trim_start_matches("/r/").parse().unwrap_or(0);
            if n == 0 {
                html("<title>End</title><p>Arrived.</p>")
            } else {
                redirect(&format!("/r/{}", n - 1))
            }
        });
        let web = web_for(&[&site]);
        let page = web.read_page(&site.url("/r/5"), 100).unwrap();
        assert_eq!(page.title, "End");
        assert_eq!(page.text, "Arrived.");
        assert_eq!(page.url, site.url("/r/0"));
        let e = web.read_page(&site.url("/r/6"), 100).unwrap_err();
        assert!(matches!(e, WebError::Refused(_)), "{e:?}");
    }

    #[test]
    fn page_is_reduced_to_text_and_capped() {
        let site = fake(|_| html(ARTICLE));
        let web = web_for(&[&site]);
        let page = web.read_page(&site.url("/"), 1000).unwrap();
        assert_eq!(page.title, "Fake & title");
        assert!(!page.truncated);
        assert!(page.text.contains("DDR5 prices"), "{}", page.text);
        assert!(
            page.text
                .contains("A 16 GB DDR4-3200 stick costs about 50 euros today."),
            "{}",
            page.text
        );
        assert!(
            page.text.contains("Prices fell in November."),
            "{}",
            page.text
        );
        for gone in [
            "<",
            "alert",
            "hidden",
            "Nav link",
            "Site header",
            "buy now",
            "Copyright",
        ] {
            assert!(!page.text.contains(gone), "{gone:?} in {}", page.text);
        }

        let long = format!(
            "<title>Long</title><main>{}</main>",
            "<p>word word word.</p>".repeat(200)
        );
        let site = fake(move |_| html(&long));
        let page = web_for(&[&site]).read_page(&site.url("/"), 50).unwrap();
        assert!(page.truncated);
        assert!(estimate_tokens(&page.text) <= 50, "{}", page.text);
        assert!(page.text.ends_with(CUT_MARK), "{}", page.text);
        assert!(page.text.starts_with("word word word."), "{}", page.text);
    }

    /// None of these tags is ever closed.
    #[test]
    fn a_page_made_to_parse_slowly_is_given_up_on() {
        let page = "<div>".repeat(60_000);
        let e = readable(&page, Instant::now() + Duration::from_millis(300)).unwrap_err();
        assert!(e.to_string().contains("timed out"), "{e}");
    }

    #[test]
    fn page_cap_is_clamped_to_six_thousand_tokens() {
        let long = format!(
            "<main>{}</main>",
            "<p>lorem ipsum dolor sit amet.</p>".repeat(2_000)
        );
        let site = fake(move |_| html(&long));
        let page = web_for(&[&site])
            .read_page(&site.url("/"), 1_000_000)
            .unwrap();
        assert!(page.truncated);
        assert!(estimate_tokens(&page.text) <= MAX_PAGE_TOKENS);
        assert!(estimate_tokens(&page.text) > MAX_PAGE_TOKENS - 50);
    }

    #[test]
    fn plain_text_is_read_as_is() {
        let site = fake(|_| {
            http(
                "200 OK",
                &[
                    ("Content-Type", "text/plain; charset=utf-8"),
                    ("Content-Length", "23"),
                ],
                b"line one\n\n\n\nline <two>\n",
            )
        });
        let page = web_for(&[&site])
            .read_page(&site.url("/x.txt"), 100)
            .unwrap();
        assert_eq!(page.title, "");
        assert_eq!(page.text, "line one\n\nline <two>");
    }

    #[test]
    fn non_html_and_oversized_bodies_are_refused() {
        let binary = fake(|_| {
            http(
                "200 OK",
                &[
                    ("Content-Type", "application/octet-stream"),
                    ("Content-Length", "4"),
                ],
                b"\x7fELF",
            )
        });
        let untyped = fake(|_| http("200 OK", &[("Content-Length", "2")], b"hi"));
        let big = "a".repeat(3 << 20);
        let big2 = big.clone();
        let declared = fake(move |_| html(&big));
        // No Content-Length: only the read limit can stop it.
        let streamed =
            fake(move |_| http("200 OK", &[("Content-Type", "text/html")], big2.as_bytes()));
        let missing = fake(|_| {
            http(
                "404 Not Found",
                &[("Content-Type", "text/html"), ("Content-Length", "0")],
                b"",
            )
        });
        let web = web_for(&[&binary, &untyped, &declared, &streamed, &missing]);
        for f in [&binary, &untyped, &declared, &streamed, &missing] {
            let e = web.read_page(&f.url("/"), 100);
            assert!(e.is_err(), "{} gave {e:?}", f.url("/"));
        }
        let e = web.read_page(&declared.url("/"), 100).unwrap_err();
        assert!(e.to_string().contains("larger"), "{e}");
        let e = web.read_page(&streamed.url("/"), 100).unwrap_err();
        assert!(e.to_string().contains("larger"), "{e}");
    }

    fn searx(n: usize) -> Vec<u8> {
        let results: Vec<_> = (0..n)
            .map(|i| {
                serde_json::json!({
                    "title": format!("Result {i}"),
                    "url": format!("https://shop{i}.example/ddr4"),
                    "content": format!("Snippet {i}"),
                    "engine": "fake",
                })
            })
            .collect();
        let body = serde_json::json!({ "query": "q", "results": results }).to_string();
        http(
            "200 OK",
            &[
                ("Content-Type", "application/json"),
                ("Content-Length", &body.len().to_string()),
            ],
            body.as_bytes(),
        )
    }

    #[test]
    fn searxng_json_is_parsed_and_limited() {
        let engine = fake(|_| searx(10));
        let web = Web::new(&engine.url(""), None).unwrap();
        let hits = web.search("ddr4 price & more", 5).unwrap();
        assert_eq!(hits.len(), 5);
        assert_eq!(
            hits[0],
            SearchHit {
                title: "Result 0".into(),
                url: "https://shop0.example/ddr4".into(),
                snippet: "Snippet 0".into(),
            }
        );
        assert_eq!(hits[4].title, "Result 4");
        let asked = &engine.seen()[0];
        assert!(asked.contains("/search?"), "{asked}");
        assert!(asked.contains("q=ddr4+price+%26+more"), "{asked}");
        assert!(asked.contains("format=json"), "{asked}");
    }

    #[test]
    fn search_max_is_clamped_to_ten() {
        let engine = fake(|_| searx(15));
        let web = Web::new(&format!("{}/searx/", engine.url("")), None).unwrap();
        assert_eq!(web.search("x", 50).unwrap().len(), MAX_HITS);
        assert!(
            engine.seen()[0].contains("/searx/search?"),
            "{:?}",
            engine.seen()
        );
    }

    #[test]
    fn searxng_errors_are_reported() {
        let broken = fake(|_| http("200 OK", &[("Content-Length", "5")], b"oops!"));
        assert!(
            Web::new(&broken.url(""), None)
                .unwrap()
                .search("x", 5)
                .is_err()
        );
        let down = fake(|_| http("502 Bad Gateway", &[("Content-Length", "0")], b""));
        assert!(
            Web::new(&down.url(""), None)
                .unwrap()
                .search("x", 5)
                .is_err()
        );
    }

    /// A fake SOCKS5 proxy: records each CONNECT target, then answers as `respond` would.
    fn fake_socks(respond: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static) -> Fake {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let respond: Respond = Arc::new(respond);
        let log = seen.clone();
        thread::spawn(move || {
            for mut s in listener.incoming().flatten() {
                let (respond, log) = (respond.clone(), log.clone());
                thread::spawn(move || {
                    let mut head = [0u8; 2];
                    s.read_exact(&mut head).unwrap();
                    let mut methods = vec![0u8; head[1] as usize];
                    s.read_exact(&mut methods).unwrap();
                    s.write_all(&[5, 0]).unwrap();
                    let mut req = [0u8; 4];
                    s.read_exact(&mut req).unwrap();
                    let host = match req[3] {
                        3 => {
                            let mut len = [0u8; 1];
                            s.read_exact(&mut len).unwrap();
                            let mut name = vec![0u8; len[0] as usize];
                            s.read_exact(&mut name).unwrap();
                            String::from_utf8(name).unwrap()
                        }
                        1 => {
                            let mut ip = [0u8; 4];
                            s.read_exact(&mut ip).unwrap();
                            std::net::Ipv4Addr::from(ip).to_string()
                        }
                        other => panic!("address type {other}"),
                    };
                    let mut port = [0u8; 2];
                    s.read_exact(&mut port).unwrap();
                    log.lock()
                        .unwrap()
                        .push(format!("{host}:{}", u16::from_be_bytes(port)));
                    s.write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap();
                    answer_http(s, &respond, &Mutex::new(Vec::new()));
                });
            }
        });
        Fake { port, seen }
    }

    #[test]
    fn the_proxy_carries_search_and_fetch_and_resolves_names() {
        let tor = fake_socks(|path| {
            if path.starts_with("/search") {
                searx(3)
            } else {
                html(ARTICLE)
            }
        });
        let proxy = format!("socks5h://127.0.0.1:{}", tor.port);
        // `.invalid` never resolves locally: only the proxy can reach these.
        let web = Web::allowing("http://searx.invalid", Some(&proxy), &[]).unwrap();
        assert_eq!(web.search("q", 5).unwrap().len(), 3);
        let page = web.read_page("http://news.invalid/a", 1000).unwrap();
        assert!(page.text.contains("Prices fell"), "{}", page.text);
        assert_eq!(tor.seen(), vec!["searx.invalid:80", "news.invalid:80"]);

        // Inward targets are still refused before anything reaches the proxy.
        for u in [
            "http://127.0.0.1:9050/",
            "http://localhost/",
            "http://10.0.0.1/",
            "http://[::1]/",
        ] {
            let e = web.read_page(u, 100).unwrap_err();
            assert!(matches!(e, WebError::Refused(_)), "{u}: {e:?}");
        }
        assert_eq!(tor.seen().len(), 2);
    }

    #[test]
    fn a_searxng_on_loopback_is_reached_directly_even_with_a_proxy() {
        let tor = fake_socks(|_| searx(1));
        let engine = fake(|_| searx(2));
        let proxy = format!("socks5h://127.0.0.1:{}", tor.port);
        let web = Web::new(&engine.url(""), Some(&proxy)).unwrap();
        assert_eq!(web.search("q", 5).unwrap().len(), 2);
        assert!(tor.seen().is_empty());
    }

    #[test]
    fn a_proxy_with_searxng_on_loopback_is_announced() {
        let tor = Some("socks5h://127.0.0.1:9050");
        let notice = Web::new("http://127.0.0.1:8888", tor)
            .unwrap()
            .startup_notice()
            .expect("a notice");
        assert!(notice.contains("page reads through Tor"), "{notice}");
        assert!(notice.contains("SearXNG's own outgoing proxy"), "{notice}");
        let notice = Web::new("http://localhost:8888/searx/", tor)
            .unwrap()
            .startup_notice();
        assert!(notice.is_some());
        // Nothing to say without a proxy, or when search goes through it too.
        assert_eq!(
            Web::new("http://127.0.0.1:8888", None)
                .unwrap()
                .startup_notice(),
            None
        );
        assert_eq!(
            Web::new("https://searx.invalid", tor)
                .unwrap()
                .startup_notice(),
            None
        );
    }

    #[test]
    fn search_titles_and_snippets_are_clipped() {
        let engine = fake(|_| {
            let body = serde_json::json!({ "results": [{
                "title": "T".repeat(10_000),
                "url": "https://flood.example/",
                "content": "word ".repeat(2_000),
            }]})
            .to_string();
            http(
                "200 OK",
                &[
                    ("Content-Type", "application/json"),
                    ("Content-Length", &body.len().to_string()),
                ],
                body.as_bytes(),
            )
        });
        let hits = Web::new(&engine.url(""), None)
            .unwrap()
            .search("q", 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        let (title, snippet) = (&hits[0].title, &hits[0].snippet);
        assert!(
            title.chars().count() <= MAX_TITLE_CHARS + 1,
            "{}",
            title.len()
        );
        assert!(title.starts_with("TTTT"));
        assert!(
            snippet.chars().count() <= MAX_SNIPPET_CHARS + 1,
            "{}",
            snippet.len()
        );
        assert!(snippet.starts_with("word word"));
    }

    #[test]
    fn only_a_socks5h_proxy_is_accepted() {
        for p in [
            "http://127.0.0.1:8080",
            "socks5://127.0.0.1:9050",
            "socks4://127.0.0.1:9050",
            "nonsense",
        ] {
            assert!(Web::new("http://127.0.0.1:8888", Some(p)).is_err(), "{p}");
        }
        assert!(Web::new("http://127.0.0.1:8888", Some("socks5h://127.0.0.1:9050")).is_ok());
        assert!(Web::new("not a url", None).is_err());
    }
}
