# API rate limits

The REST API allows 1200 requests per minute per API key on the Enterprise tier.

Exceeding the limit returns HTTP 429 with a Retry-After header.