# SkyCell

Chuanwen Li, Yu Gu, Jianzhong Qi and Ge Yu, [SkyCell](https://arxiv.org/abs/2107.09993). The [upstream source](https://github.com/chiewen/SkyCell/tree/63ed9d0ce094d3d1cb5dd8204eaa1e932b19529a) implements a 3D GPU query. The Linux port preserves duplicate IDs and widens binary32 input to binary64 during Build. The default grid depth is 7. Use the diagnostic build with --gates or --oracle FILE N OUTPUT for independent validation.

Build with `make SkyCell` from the release root. See [source hashes](../sources.sha256).
