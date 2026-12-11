# Security

## Scope

The HTTP service in `api.py` is the only network facing part of this
project. The batch pipeline reads and writes local files chosen by the
operator. This document covers the service. It is designed for local or
trusted network use. A public deployment still needs TLS in front of
it, real keys, and a process supervisor.

## Threat model

1. An unauthenticated caller tries to use the detector or read the
   stored metrics.
2. A caller with a read key tries to reach admin data.
3. A caller uploads a file that is not an image, a file with a misleading
   name, or a crafted image meant to crash or exploit the decoder.
4. A caller sends a very large file or a very large image to exhaust
   memory.
5. A caller uses a path traversal filename to write outside the project
   directory.
6. A caller floods the service with requests.
7. An error response leaks internal paths, versions, or stack traces
   that help an attacker.

## Authentication and authorization

Every endpoint except `/health` requires an `X-API-Key` header. Keys
come from the `DETECTOR_READ_KEY` and `DETECTOR_ADMIN_KEY` environment
variables. The defaults in the code are documented local development
values. They are not secrets and must be replaced before the service is
shared. Real keys belong in the environment or a secret manager, never
in the repository, and the `.gitignore` file excludes `.env` files.

Key comparison uses `hmac.compare_digest`. A missing or wrong key
returns status 401 with a generic message. The read role may detect
shapes. The admin role may also read the stored metrics. A read key on
the metrics endpoint returns status 403. The health endpoint is public
and returns only the service name and an ok status.

## Upload controls

1. Request size is capped at 5 MB by Flask before the handler runs, and
   the handler checks the file size again. Oversized requests return
   status 413.
2. The filename extension must be one of png, jpg, jpeg, bmp, or webp
   when an extension is present.
3. The file signature bytes must match PNG, JPEG, BMP, or WebP. A text
   file renamed to `.png` is rejected here.
4. The bytes must fully decode with OpenCV. Content that passes the
   signature check but does not decode is rejected with status 400.
5. Decoded dimensions must be between 32 and 4096 pixels on each side,
   with at most about 16 million pixels in total. This bounds the
   memory one request can make the pipeline allocate.
6. Uploaded content is never executed, never imported, and never passed
   to a shell. It is decoded as pixels and nothing else.

## Path traversal protection

The client filename is never used on disk. The image is decoded from
memory, processed, and discarded. A filename such as `../../evil.png`
is treated as a label for the extension check only, and no file is
created. The metrics endpoint reads one fixed path inside the project
and takes no path input from the caller.

## Rate limiting

A simple in memory limiter allows 120 requests per minute per client
address by default, set by `DETECTOR_RATE_LIMIT_PER_MINUTE`. The health
endpoint is exempt. Excess requests return status 429. The limiter
lives in one process, so it resets on restart and does not coordinate
across workers. A public deployment should also rate limit at the
reverse proxy.

## Response hardening

Every response carries `X-Content-Type-Options: nosniff`,
`X-Frame-Options: DENY`, a content security policy of
`default-src 'none'` with `frame-ancestors 'none'`,
`Referrer-Policy: no-referrer`, and `Cache-Control: no-store`. Error
responses are short JSON objects with one generic message. They contain
no stack trace, no file path, and no library version. The server binds
to 127.0.0.1 by default.

## What is not stored

1. Uploaded images are held in memory for one request and then
   discarded. They are not written to disk and not logged.
2. API keys are read from the environment at startup and are not logged
   or returned in any response.
3. Detection results are returned to the caller and not saved. The only
   stored data the service reads is the batch summary in
   `output/summary.json`.

## Known limits

1. OpenCV decoding of untrusted images is the largest remaining risk.
   Keeping OpenCV updated and running the service with least privilege
   reduce the impact of a decoder flaw.
2. Keys are shared secrets with no per user identity, expiry, or
   rotation built in. Rotation means changing the environment values
   and restarting.
3. There is no TLS in the service itself. Keys sent over plain HTTP on
   an untrusted network can be read in transit.
