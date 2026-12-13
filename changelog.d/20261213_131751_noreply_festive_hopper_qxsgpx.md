### Security

- ebaml writes and reads JSON with msgspec, and no longer depends on orjson. orjson 3.10.6 to 3.13.0 have unpatched vulnerabilities in its parser and writer (Trail of Bits, December 2026).

### Changed

- The table of token weights, the file of learned weights and the lines of a graph text are checked against their fields when ebaml reads them. A field of the wrong type gives the same error as a missing field.
