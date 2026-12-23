//! Retrying a failed request.
//!
//! Every request to a provider goes through `translate` or `chat_json`, and both run here: a
//! request that fails, **for whatever reason** (no connection, a timeout, any HTTP error status,
//! an answer that is empty or cannot be read), is sent again as many times, and after as long a
//! wait, as the user chose in the translation settings (`Translator::set_retry`).

use std::{future::Future, sync::RwLock, time::Duration};

use crate::Result;

/// The most retries a request may be given.
pub const MAX_RETRIES: u32 = 10;
/// The longest wait, in seconds, before a retry.
pub const MAX_DELAY_SECS: u32 = 300;

/// How many times a failed request is sent again, and the wait before each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Sends after the first one. 0 sends each request once.
    pub retries: u32,
    /// The wait before each retry.
    pub delay: Duration,
}

impl RetryPolicy {
    pub const DEFAULT: Self = Self {
        retries: 3,
        delay: Duration::from_secs(5),
    };

    /// The policy of `retries` retries `delay_secs` apart, held to `MAX_RETRIES` and
    /// `MAX_DELAY_SECS`.
    #[must_use]
    pub fn new(retries: u32, delay_secs: u32) -> Self {
        Self {
            retries: retries.min(MAX_RETRIES),
            delay: Duration::from_secs(u64::from(delay_secs.min(MAX_DELAY_SECS))),
        }
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

static POLICY: RwLock<RetryPolicy> = RwLock::new(RetryPolicy::DEFAULT);

/// The policy requests follow now.
pub(super) fn policy() -> RetryPolicy {
    *POLICY.read().unwrap_or_else(|error| error.into_inner())
}

/// Sets the policy of every request sent from now on.
pub(crate) fn set_policy(policy: RetryPolicy) {
    *POLICY.write().unwrap_or_else(|error| error.into_inner()) = policy;
}

/// Runs `attempt` until it succeeds or the retries of `policy` are spent, and returns the last
/// error. Dropping the future (the run was stopped) ends the wait at once.
pub(super) async fn with_retries<T, F, Fut>(
    policy: RetryPolicy,
    provider: &str,
    mut attempt: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut retried = 0;
    loop {
        match attempt().await {
            Ok(value) => return Ok(value),
            Err(error) if retried < policy.retries => {
                retried += 1;
                tracing::warn!(
                    provider,
                    error = %format!("{error:#}"),
                    attempt = retried,
                    retries = policy.retries,
                    wait_secs = policy.delay.as_secs(),
                    "the request failed; sending it again"
                );
                tokio::time::sleep(policy.delay).await;
            }
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    #[test]
    fn the_policy_is_held_to_its_limits() {
        let policy = RetryPolicy::new(1_000, 1_000_000);
        assert_eq!(policy.retries, MAX_RETRIES);
        assert_eq!(policy.delay, Duration::from_secs(u64::from(MAX_DELAY_SECS)));
    }

    async fn run(retries: u32, failures: u32) -> (Result<u32>, u32) {
        let calls = AtomicU32::new(0);
        let result = with_retries(RetryPolicy::new(retries, 0), "test", || {
            let number = calls.fetch_add(1, Ordering::SeqCst) + 1;
            async move {
                if number <= failures {
                    Err(anyhow::anyhow!("failure {number}").into())
                } else {
                    Ok(number)
                }
            }
        })
        .await;
        (result, calls.load(Ordering::SeqCst))
    }

    #[tokio::test]
    async fn every_failure_is_retried_as_many_times_as_chosen() {
        let (result, calls) = run(3, 2).await;
        assert_eq!((result.unwrap(), calls), (3, 3));
        let (result, calls) = run(2, 10).await;
        assert!(result.unwrap_err().to_string().contains("failure 3"));
        assert_eq!(calls, 3);
        let (result, calls) = run(0, 10).await;
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn each_retry_waits_the_chosen_time() {
        let started = tokio::time::Instant::now();
        let result: Result<()> = with_retries(RetryPolicy::new(3, 7), "test", || async {
            Err(anyhow::anyhow!("no").into())
        })
        .await;
        assert!(result.is_err());
        assert_eq!(started.elapsed().as_secs(), 21);
    }
}
