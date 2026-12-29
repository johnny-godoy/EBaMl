### Fixed

- `describe_ebm` starts no other graph after an error that stops the whole call, such as a missing or rejected API key. The sync form could send requests for more graphs after the first error.
