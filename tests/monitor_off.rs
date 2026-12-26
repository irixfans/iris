//! `IRIS_MONITOR` off keeps the monitor's port closed. Its own process: the flag is global.

use std::sync::Arc;

use iris::monitor::Monitor;

#[test]
fn the_monitor_serves_unless_it_is_turned_off() {
    let started = || {
        let monitor = Arc::new(Monitor::new());
        monitor.clone().start_server("127.0.0.1:0".into());
        let bound = monitor.bound_addr();
        monitor.shutdown();
        bound
    };
    assert!(started().is_some());
    iris::env_vars::MONITOR.set(false);
    assert!(started().is_none());
}
