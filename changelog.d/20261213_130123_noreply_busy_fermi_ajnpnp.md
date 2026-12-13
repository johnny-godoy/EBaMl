### Fixed

- The Linux wheels ship the compiled kernels without debug symbols. The release check rejected them, so the versions after 0.17.0 got a tag but no GitHub release and no upload.
