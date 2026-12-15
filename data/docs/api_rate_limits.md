# API Rate Limits

The Acme Cloud API allows 600 requests per minute for each API key on the Standard plan and 3,000 requests per minute on the Pro plan. Limits are counted in a rolling one-minute window.

When you go over the limit, the API answers with HTTP status 429 (Too Many Requests) and a Retry-After header that tells you how many seconds to wait. Requests that exceed the limit are not processed and do not count toward your monthly usage.

To avoid rate limit errors, spread requests over time, cache responses that rarely change, and retry with exponential backoff. Enterprise customers can ask support for a custom limit.
