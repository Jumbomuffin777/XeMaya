<!--
SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# XeMaya 0.4.0

Thank you, [@sheigl](https://github.com/sheigl) (Steven Heigl), for bringing
[NemoChonk-Nano-95B to XeMaya](https://github.com/Jumbomuffin777/XeMaya/pull/8) and testing the SYCL port on Intel Arc.

## NemoChonk-Nano-95B

The catalog finds the GGUF and its optional MTP head and Pixtral projector. The server supports
Mistral v15 prompts, streamed reasoning and tool calls. A matching projector enables pictures.

**The NemoChonk engine is a separate build.** The Linux download includes its source and build script.
Follow the [NemoChonk instructions](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.4.0/INSTALL.md#nemochonk)
before scanning for this model. The generated config defaults to two GPUs. Image token counts are estimates,
low detail still reads the full image, and PDFs supply text only. Older Arc cards and Windows remain unverified.
See the [contributor's tests and measurements](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.4.0/xemaya/STATUS.md).

## Other changes

- Thanks to [@khayashi4337](https://github.com/Jumbomuffin777/XeMaya/pull/6) for combining GLM-5.3's three
  KDA short convolutions and their snapshots in one launch. Set `STRATA_KDA_CONV3=0` to use the previous path.
- Stopping during prefill now parks workers and drains GPU queues before exit. The separate mid-request
  reset in [#4](https://github.com/Jumbomuffin777/XeMaya/issues/4) could not be reproduced on retest.
  Its cause remains unknown.
- The build now accepts Ubuntu 24.04's older xe kernel headers.

## Install on Linux x86-64 with Intel Arc

Download the Linux archive and SHA256SUMS. The source archive is also available separately.

```bash
sha256sum -c SHA256SUMS --ignore-missing
tar -xf xemaya-0.4.0-linux-x86_64.tar.xz
cd xemaya-0.4.0
./xemaya.sh setup
./xemaya.sh doctor
./xemaya.sh models /path/to/your/models
```

See [installation and limitations](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.4.0/INSTALL.md)
and [third-party notices](https://github.com/Jumbomuffin777/XeMaya/blob/xemaya-0.4.0/NOTICE).
