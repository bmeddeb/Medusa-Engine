# Usage: awk -f scripts/startup.awk target/startup.csv
# Check pair zero but exclude it from all medians. Compute changes within pairs.
BEGIN {
    FS = ","
    pairs["short"] = 6
    pairs["context"] = 3
    reply["short"] = "42,30,Stop,1610463765e63c25d15715fc17e168f16da3f4cdc62b2e97687af7dac1841cd0"
    reply["context"] = "1054,16,Limit,942f8ee52e23a58c77ec8bcdfe5484011c537bdbc0e64ade9e05254982cec0aa"
}
function fail(reason) {
    print "Invalid startup data at line " NR ": " reason > "/dev/stderr"
    failed = 1
    exit 1
}
function median(v, n,    i, j, x) {
    for (i = 2; i <= n; i++) {
        x = v[i]
        for (j = i - 1; j && v[j] > x; j--) v[j+1] = v[j]
        v[j+1] = x
    }
    return (v[int((n+1)/2)] + v[int((n+2)/2)]) / 2
}
function report(task, label, col, unit,    n, i, a, b, saved, drop, factor) {
    n = pairs[task]
    for (i = 1; i <= n; i++) {
        a[i] = data[task,i,"prefill",col] / unit
        b[i] = data[task,i,"startup",col] / unit
        saved[i] = a[i] - b[i]
        drop[i] = 100 * (1 - b[i] / a[i])
        factor[i] = a[i] / b[i]
    }
    printf "%-8s %5d %-14s %9.1f %9.1f %9.1f %8.2f%% %7.2fx\n", task,n,label,median(a,n),median(b,n),median(saved,n),median(drop,n),median(factor,n)
}
NR == 1 {
    if ($0 != "case,phase,pair,order,variant,prompt_tokens,generated_tokens,finish,device_ms,load_ms,first_ms,total_ms,wall_s,binary_bytes,peak_rss_bytes,peak_footprint_bytes,sha256") fail("unexpected header")
    next
}
{
    if (NF != 17 || !($1 in pairs) || $3 !~ /^[0-6]$/ || $3 > pairs[$1]) fail("invalid case or pair")
    if ($2 != ($3 ? "measured" : "initial") || $4 !~ /^[12]$/ || $5 != (($3+$4)%2 ? "prefill" : "startup")) fail("invalid phase or order")
    if (seen[$1,$3,$5]++) fail("duplicate measurement")
    if (($6 "," $7 "," $8 "," $17) != reply[$1]) fail("unexpected reply")
    if ($9 !~ /^[0-9]+$/ || $13 !~ /^[0-9]+([.][0-9]+)?$/ || !$13) fail("invalid device or wall time")
    for (i = 10; i <= 16; i++) {
        if (i == 13) continue
        if ($i !~ /^[1-9][0-9]*$/ || (i <= 12 && $i < $(i-1))) fail("invalid timing or size")
        data[$1,$3,$5,i] = $i
    }
}
END {
    if (failed) exit 1
    if (NR != 23) fail("expected two initial pairs and nine measured pairs")
    printf "%-8s %5s %-14s %9s %9s %9s %9s %8s\n", "case","pairs","metric","prefill","startup","saved","drop","factor"
    for (k = 1; k <= 2; k++) {
        task = k == 1 ? "short" : "context"
        report(task, "load ms", 10, 1)
        report(task, "first text ms", 11, 1)
        report(task, "total ms", 12, 1)
        report(task, "RSS MiB", 15, 1048576)
        report(task, "footprint MiB", 16, 1048576)
    }
}
