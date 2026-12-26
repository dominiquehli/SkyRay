"""Instrument only a separate diagnostic build. No timing comparisons."""
from pathlib import Path
import sys,hashlib,shutil
if len(sys.argv)!=4:raise SystemExit('make_counters.py SOURCE_DIR NEW_DIRECTORY SOURCE.sha256')
p=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
if out.exists():raise SystemExit("use a new directory")
from source_subset import validated
items=validated(p,sys.argv[3])
q=Path('src/skyray/blocks.cu')
s=(p/q).read_text()
def sub(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
sub('Id bundle, unsigned char *flags) {','''Id bundle, unsigned char *flags,
                       unsigned long long *counts) {''')
sub('  bool found = false;', '''  // Per-lane counters, reduced to one set of totals per query.
  unsigned long long c[6] = {};
  bool found = false;''')
sub('      const Id word = block * (tile / 32) + lane;', '''      if (!lane) {
        ++c[0];
        c[1] += min(tile, n - block * tile);
      }
      const Id word = block * (tile / 32) + lane;''')
sub('      while (remain) {','''      c[2] += remain != 0;
      c[3] += __popc(remain);
      while (remain) {''')
sub('        if (p != id && dominates(','''        if (p != id) ++c[4];
        if (p != id && dominates(''')
sub('  if (!lane) flags[id] = !found;', '''  if (!lane) {
    flags[id] = !found;
    c[5] = found;
  }
  for (int k = 0; k < 6; ++k) {
    for (int off = 16; off > 0; off /= 2)
      c[k] += __shfl_down_sync(full, c[k], off);
    if (!lane) atomicAdd(counts + k, c[k]);
  }''')
sub('  SKYRAY_RECORD(m["time_verify"] =) rt_.measure([&] {','''  if (!audit_) throw std::runtime_error("diagnostics require --check-tiles");
  unsigned long long host[6] = {};
  Buffer counts(rt_.memory);
  counts.resize(sizeof(host));
  check(cudaMemsetAsync(counts.as<void>(), 0, sizeof(host), rt_.stream));
  SKYRAY_RECORD(m["time_verify"] =) rt_.measure([&] {''')
sub('        n_, width_, tiles_, bundle_, flags);','        n_, width_, tiles_, bundle_, flags, counts.as<unsigned long long>());')
sub('  });\n}\n} // namespace fusion','''  });
  check(cudaMemcpyAsync(host, counts.as<void>(), sizeof(host), cudaMemcpyDeviceToHost, rt_.stream));
  check(cudaStreamSynchronize(rt_.stream));
  const char *names[] = {"count_point_blocks","count_block_members","count_nonempty_words",
                         "count_survivor_bits","count_strict_tests","count_dominated"};
  for (int k = 0; k < 6; ++k) m[names[k]] = double(host[k]);
}
} // namespace fusion''')
out.mkdir(parents=True)
for name in items:
    (out/name).parent.mkdir(parents=True,exist_ok=True)
    if Path(name)==q:(out/name).write_text('#ifdef SKYRAY_TIMING\n#error "Counters require the diagnostic profile"\n#endif\n' + s)
    else:shutil.copyfile(p/name,out/name)
print("Created diagnostics in",out,". Use only in an independent --check-tiles campaign.")
