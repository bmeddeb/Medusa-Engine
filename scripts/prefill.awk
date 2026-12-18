# Summarize the paired_prefill test. Reject incomplete or unequal replies.
# Usage: awk -f scripts/prefill.awk target/prefill-pairs.csv
BEGIN { FS = "," }
function fail(reason) {
    print "Invalid prefill data at line " NR ": " reason > "/dev/stderr"
    failed = 1
    exit 1
}
function median(values, n,    i, j, x) {
    for (i = 2; i <= n; i++) {
        x = values[i]
        for (j = i - 1; j && values[j] > x; j--) values[j+1] = values[j]
        values[j+1] = x
    }
    return (values[int((n+1)/2)] + values[int((n+2)/2)]) / 2
}
NR == 1 {
    if ($1 != "case" || $9 != "sha256" || $10 != "first_us") fail("expected paired timing header")
    next
}
{
    if ($4 != "kv16" && $4 != "prefill") fail("unknown variant")
    if ($2 !~ /^[1-9][0-9]*$/ || $3 !~ /^[12]$/ || $10 !~ /^[1-9][0-9]*$/) fail("invalid pair, order or time")
    if ($6 != 15 || $11 != 16 || $12 != "Limit" || length($9) != 64 || $9 !~ /^[0-9a-f]+$/) fail("unexpected output")
    if (!($1 in tokens)) {
        names[++count] = $1
        tokens[$1] = $5
        hash[$1] = $9
    }
    if (tokens[$1] != $5 || hash[$1] != $9) fail("prompt length or output changed for " $1)
    if (seen[$1,$2,$3]++ || time_us[$1,$2,$4]) fail("duplicate measurement")
    time_us[$1,$2,$4] = $10 + 0
    if ($3 == 1) first[$1,$4]++
    if ($2 > pairs[$1]) pairs[$1] = $2
}
END {
    if (failed) exit 1
    if (count != 7) fail("expected seven prompt cases")
    printf "%-9s %7s %11s %11s %12s %8s\n", "case", "tokens", "KV16 ms", "prefill ms", "paired drop", "wins"
    for (i = 1; i <= count; i++) {
        name = names[i]
        n = pairs[name]
        if (n != 4 || first[name,"kv16"] != 2 || first[name,"prefill"] != 2) fail("unbalanced pairs for " name)
        wins = 0
        for (j = 1; j <= n; j++) {
            a[j] = time_us[name,j,"kv16"]
            b[j] = time_us[name,j,"prefill"]
            if (!a[j] || !b[j]) fail("missing pair for " name)
            change[j] = 100 * (1 - b[j] / a[j])
            all[++total] = change[j]
            if (change[j] > 0) wins++
        }
        printf "%-9s %7d %11.2f %11.2f %11.2f%% %6d/%d\n", name, tokens[name], median(a,n)/1000, median(b,n)/1000, median(change,n), wins, n
    }
    printf "Median paired reduction across %d requests = %.2f%%\n", total, median(all,total)
}
