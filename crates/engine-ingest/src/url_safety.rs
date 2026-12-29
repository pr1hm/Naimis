use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use url::Url;

use engine_core::{EngineError, Result};

pub fn validate_https_url(raw: &str, allowed_hosts: &[String]) -> Result<Url> {
    let url = Url::parse(raw).map_err(|e| EngineError::UnsafeUrl(format!("invalid URL: {e}")))?;

    if url.scheme() != "https" {
        return Err(EngineError::UnsafeUrl(format!(
            "only HTTPS is permitted, got '{}'",
            url.scheme()
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(EngineError::UnsafeUrl(
            "credential-bearing URLs are rejected".to_string(),
        ));
    }
    let host = url
        .host_str()
        .ok_or_else(|| EngineError::UnsafeUrl("URL missing host".to_string()))?
        .to_ascii_lowercase();

    if host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
    {
        return Err(EngineError::UnsafeUrl(format!(
            "internal/local host '{host}' is forbidden"
        )));
    }

    if !host_matches_allowlist(&host, allowed_hosts) {
        return Err(EngineError::UnsafeUrl(format!(
            "host '{host}' is not in allowed_hosts"
        )));
    }

    Ok(url)
}

pub fn host_matches_allowlist(host: &str, allowed_hosts: &[String]) -> bool {
    let host = host.to_ascii_lowercase();
    allowed_hosts.iter().any(|allowed| {
        let a = allowed.trim().to_ascii_lowercase();
        !a.is_empty() && (host == a || host.ends_with(&format!(".{a}")))
    })
}

pub fn is_safe_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_safe_ipv4(v4),
        IpAddr::V6(v6) => is_safe_ipv6(v6),
    }
}

fn is_safe_ipv4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    if ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_documentation()
    {
        return false;
    }
    // 100.64.0.0/10 CGNAT / shared address space
    if octets[0] == 100 && (octets[1] & 0b1100_0000) == 64 {
        return false;
    }
    // 0.0.0.0/8 "this network"
    if octets[0] == 0 {
        return false;
    }
    // 192.0.0.0/24 IETF protocol assignments
    if octets[0] == 192 && octets[1] == 0 && octets[2] == 0 {
        return false;
    }
    // 198.18.0.0/15 benchmarking
    if octets[0] == 198 && (octets[1] == 18 || octets[1] == 19) {
        return false;
    }
    // 169.254.169.254 metadata (already covered by link-local, explicit guard)
    if octets == [169, 254, 169, 254] {
        return false;
    }
    true
}

fn is_safe_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_safe_ipv4(v4);
    }
    if ip.is_loopback() || ip.is_multicast() || ip.is_unspecified() {
        return false;
    }
    let segs = ip.segments();
    // fc00::/7 Unique Local Address (includes fd00:ec2::254 AWS metadata)
    if (segs[0] & 0xfe00) == 0xfc00 {
        return false;
    }
    // fe80::/10 Link-Local
    if (segs[0] & 0xffc0) == 0xfe80 {
        return false;
    }
    // 2001:db8::/32 Documentation
    if segs[0] == 0x2001 && segs[1] == 0x0db8 {
        return false;
    }
    true
}

pub fn resolve_and_validate_host(url: &Url) -> Result<Vec<SocketAddr>> {
    let host = url
        .host_str()
        .ok_or_else(|| EngineError::UnsafeUrl("URL missing host".to_string()))?;
    let port = url.port_or_known_default().unwrap_or(443);

    if let Ok(ip) = host.parse::<IpAddr>() {
        if !is_safe_ip(ip) {
            return Err(EngineError::UnsafeUrl(format!(
                "direct IP {ip} is in a forbidden range"
            )));
        }
        return Ok(vec![SocketAddr::new(ip, port)]);
    }

    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| EngineError::Fetch(format!("DNS resolution failed for {host}: {e}")))?
        .collect();

    if addrs.is_empty() {
        return Err(EngineError::Fetch(format!(
            "DNS resolution returned no addresses for {host}"
        )));
    }

    for addr in &addrs {
        if !is_safe_ip(addr.ip()) {
            return Err(EngineError::UnsafeUrl(format!(
                "host '{host}' resolved to forbidden IP {}",
                addr.ip()
            )));
        }
    }

    Ok(addrs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsafe_urls_and_ips() {
        let allowed = vec!["authorized-media.example".to_string()];
        assert!(validate_https_url("http://authorized-media.example/v.mp4", &allowed).is_err());
        assert!(
            validate_https_url("https://user:pass@authorized-media.example/v.mp4", &allowed)
                .is_err()
        );
        assert!(validate_https_url("https://evil.example/v.mp4", &allowed).is_err());
        assert!(validate_https_url("https://sub.authorized-media.example/v.mp4", &allowed).is_ok());

        assert!(!is_safe_ip("127.0.0.1".parse().unwrap()));
        assert!(!is_safe_ip("10.0.0.1".parse().unwrap()));
        assert!(!is_safe_ip("172.16.0.1".parse().unwrap()));
        assert!(!is_safe_ip("192.168.1.1".parse().unwrap()));
        assert!(!is_safe_ip("169.254.169.254".parse().unwrap()));
        assert!(!is_safe_ip("100.64.0.1".parse().unwrap()));
        assert!(!is_safe_ip("::1".parse().unwrap()));
        assert!(!is_safe_ip("fe80::1".parse().unwrap()));
        assert!(!is_safe_ip("fc00::1".parse().unwrap()));
        assert!(!is_safe_ip("::ffff:127.0.0.1".parse().unwrap()));
        assert!(is_safe_ip("93.184.216.34".parse().unwrap()));
    }
}
