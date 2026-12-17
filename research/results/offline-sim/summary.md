| method | rule | benchmark | n | accuracy % (mean ± sd over runs) | calls/item | tokens/item | output tokens/item | seconds/item | ECE |
|---|---|---|---|---|---|---|---|---|---|
| cot | first | ALL | 70 | 58.1 ± 5.9 | 1.00 | 125 | 10 | 0.0 |  |
| cot | stop2@8 | ALL | 70 | 90.0 ± 1.4 | 3.04 | 380 | 31 | 0.0 | 0.211 |
| cot | vote@3 | ALL | 70 | 71.0 ± 3.6 | 3.00 | 376 | 31 | 0.0 | 0.129 |
| cot | vote@6 | ALL | 70 | 93.8 ± 2.2 | 6.00 | 753 | 61 | 0.0 | 0.321 |
| cot | vote@8 | ALL | 70 | 94.3 ± 2.9 | 8.00 | 1004 | 81 | 0.0 | 0.331 |
| engine | first | ALL | 70 | 56.7 ± 9.3 | 1.00 | 293 | 48 | 0.0 |  |
| engine | last | ALL | 70 | 61.4 ± 1.4 | 5.83 | 2158 | 278 | 0.0 |  |
| engine | stop2@6 | ALL | 70 | 87.1 ± 1.4 | 3.03 | 1043 | 145 | 0.0 | 0.180 |
| engine | vote@6 | ALL | 70 | 90.5 ± 1.6 | 5.83 | 2158 | 278 | 0.0 | 0.287 |
| engine_nomut | first | ALL | 70 | 56.7 ± 9.3 | 1.00 | 293 | 48 | 0.0 |  |
| engine_nomut | last | ALL | 70 | 56.2 ± 7.2 | 6.00 | 2024 | 286 | 0.0 |  |
| engine_nomut | stop2@6 | ALL | 70 | 85.7 ± 1.4 | 3.16 | 1009 | 152 | 0.0 | 0.201 |
| engine_nomut | vote@6 | ALL | 70 | 88.1 ± 2.2 | 6.00 | 2024 | 286 | 0.0 | 0.298 |
| json | first | ALL | 70 | 56.7 ± 9.3 | 1.00 | 293 | 48 | 0.0 |  |
| cot | first | aime2025 | 10 | 66.7 ± 11.5 | 1.00 | 144 | 10 | 0.0 |  |
| cot | stop2@8 | aime2025 | 10 | 100.0 ± 0.0 | 3.13 | 459 | 30 | 0.0 | 0.271 |
| cot | vote@3 | aime2025 | 10 | 73.3 ± 5.8 | 3.00 | 434 | 29 | 0.0 | 0.178 |
| cot | vote@6 | aime2025 | 10 | 100.0 ± 0.0 | 6.00 | 867 | 58 | 0.0 | 0.383 |
| cot | vote@8 | aime2025 | 10 | 100.0 ± 0.0 | 8.00 | 1156 | 78 | 0.0 | 0.375 |
| engine | first | aime2025 | 10 | 70.0 ± 17.3 | 1.00 | 311 | 47 | 0.0 |  |
| engine | last | aime2025 | 10 | 76.7 ± 11.5 | 5.80 | 2259 | 275 | 0.0 |  |
| engine | stop2@6 | aime2025 | 10 | 93.3 ± 5.8 | 3.13 | 1155 | 149 | 0.0 | 0.221 |
| engine | vote@6 | aime2025 | 10 | 93.3 ± 5.8 | 5.80 | 2259 | 275 | 0.0 | 0.309 |
| engine_nomut | first | aime2025 | 10 | 70.0 ± 17.3 | 1.00 | 311 | 47 | 0.0 |  |
| engine_nomut | last | aime2025 | 10 | 56.7 ± 23.1 | 6.00 | 2136 | 283 | 0.0 |  |
| engine_nomut | stop2@6 | aime2025 | 10 | 96.7 ± 5.8 | 2.90 | 975 | 137 | 0.0 | 0.218 |
| engine_nomut | vote@6 | aime2025 | 10 | 96.7 ± 5.8 | 6.00 | 2136 | 283 | 0.0 | 0.372 |
| json | first | aime2025 | 10 | 70.0 ± 17.3 | 1.00 | 311 | 47 | 0.0 |  |
| cot | first | bbh | 20 | 46.7 ± 11.5 | 1.00 | 148 | 10 | 0.0 |  |
| cot | stop2@8 | bbh | 20 | 80.0 ± 5.0 | 2.88 | 421 | 29 | 0.0 | 0.183 |
| cot | vote@3 | bbh | 20 | 70.0 ± 0.0 | 3.00 | 445 | 30 | 0.0 | 0.072 |
| cot | vote@6 | bbh | 20 | 88.3 ± 7.6 | 6.00 | 890 | 60 | 0.0 | 0.267 |
| cot | vote@8 | bbh | 20 | 90.0 ± 5.0 | 8.00 | 1187 | 81 | 0.0 | 0.315 |
| engine | first | bbh | 20 | 51.7 ± 11.5 | 1.00 | 316 | 47 | 0.0 |  |
| engine | last | bbh | 20 | 58.3 ± 12.6 | 5.92 | 2329 | 280 | 0.0 |  |
| engine | stop2@6 | bbh | 20 | 75.0 ± 5.0 | 2.92 | 1062 | 138 | 0.0 | 0.123 |
| engine | vote@6 | bbh | 20 | 83.3 ± 2.9 | 5.92 | 2329 | 280 | 0.0 | 0.220 |
| engine_nomut | first | bbh | 20 | 51.7 ± 11.5 | 1.00 | 316 | 47 | 0.0 |  |
| engine_nomut | last | bbh | 20 | 60.0 ± 8.7 | 6.00 | 2157 | 283 | 0.0 |  |
| engine_nomut | stop2@6 | bbh | 20 | 83.3 ± 5.8 | 3.05 | 1043 | 144 | 0.0 | 0.211 |
| engine_nomut | vote@6 | bbh | 20 | 88.3 ± 7.6 | 6.00 | 2157 | 283 | 0.0 | 0.286 |
| json | first | bbh | 20 | 51.7 ± 11.5 | 1.00 | 316 | 47 | 0.0 |  |
| cot | first | gsm8k | 20 | 56.7 ± 7.6 | 1.00 | 117 | 10 | 0.0 |  |
| cot | stop2@8 | gsm8k | 20 | 100.0 ± 0.0 | 3.28 | 382 | 32 | 0.0 | 0.310 |
| cot | vote@3 | gsm8k | 20 | 65.0 ± 13.2 | 3.00 | 350 | 29 | 0.0 | 0.211 |
| cot | vote@6 | gsm8k | 20 | 100.0 ± 0.0 | 6.00 | 699 | 57 | 0.0 | 0.367 |
| cot | vote@8 | gsm8k | 20 | 100.0 ± 0.0 | 8.00 | 933 | 77 | 0.0 | 0.356 |
| engine | first | gsm8k | 20 | 53.3 ± 20.2 | 1.00 | 284 | 47 | 0.0 |  |
| engine | last | gsm8k | 20 | 48.3 ± 5.8 | 5.70 | 2055 | 268 | 0.0 |  |
| engine | stop2@6 | gsm8k | 20 | 96.7 ± 5.8 | 3.20 | 1083 | 150 | 0.0 | 0.283 |
| engine | vote@6 | gsm8k | 20 | 96.7 ± 5.8 | 5.70 | 2055 | 268 | 0.0 | 0.379 |
| engine_nomut | first | gsm8k | 20 | 53.3 ± 20.2 | 1.00 | 284 | 47 | 0.0 |  |
| engine_nomut | last | gsm8k | 20 | 55.0 ± 13.2 | 6.00 | 1974 | 284 | 0.0 |  |
| engine_nomut | stop2@6 | gsm8k | 20 | 91.7 ± 7.6 | 3.62 | 1146 | 172 | 0.0 | 0.291 |
| engine_nomut | vote@6 | gsm8k | 20 | 91.7 ± 7.6 | 6.00 | 1974 | 284 | 0.0 | 0.369 |
| json | first | gsm8k | 20 | 53.3 ± 20.2 | 1.00 | 284 | 47 | 0.0 |  |
| cot | first | math500 | 20 | 66.7 ± 10.4 | 1.00 | 102 | 11 | 0.0 |  |
| cot | stop2@8 | math500 | 20 | 85.0 ± 8.7 | 2.92 | 296 | 32 | 0.0 | 0.137 |
| cot | vote@3 | math500 | 20 | 76.7 ± 7.6 | 3.00 | 306 | 34 | 0.0 | 0.133 |
| cot | vote@6 | math500 | 20 | 90.0 ± 0.0 | 6.00 | 611 | 67 | 0.0 | 0.297 |
| cot | vote@8 | math500 | 20 | 90.0 ± 5.0 | 8.00 | 815 | 89 | 0.0 | 0.300 |
| engine | first | math500 | 20 | 58.3 ± 2.9 | 1.00 | 269 | 49 | 0.0 |  |
| engine | last | math500 | 20 | 70.0 ± 5.0 | 5.90 | 2040 | 289 | 0.0 |  |
| engine | stop2@6 | math500 | 20 | 86.7 ± 7.6 | 2.93 | 928 | 144 | 0.0 | 0.147 |
| engine | vote@6 | math500 | 20 | 90.0 ± 10.0 | 5.90 | 2040 | 289 | 0.0 | 0.249 |
| engine_nomut | first | math500 | 20 | 58.3 ± 2.9 | 1.00 | 269 | 49 | 0.0 |  |
| engine_nomut | last | math500 | 20 | 53.3 ± 5.8 | 6.00 | 1885 | 293 | 0.0 |  |
| engine_nomut | stop2@6 | math500 | 20 | 76.7 ± 12.6 | 2.93 | 857 | 145 | 0.0 | 0.097 |
| engine_nomut | vote@6 | math500 | 20 | 80.0 ± 15.0 | 6.00 | 1885 | 293 | 0.0 | 0.214 |
| json | first | math500 | 20 | 58.3 ± 2.9 | 1.00 | 269 | 49 | 0.0 |  |

Paired difference vs reference, accuracy points, 95% bootstrap CI over items (each item averaged over runs):

- cot/vote@3 - cot/first: +12.9 [+7.6, +18.1] (n=70)
- cot/vote@6 - cot/first: +35.7 [+29.5, +42.4] (n=70)
- cot/vote@8 - cot/first: +36.2 [+29.5, +42.9] (n=70)
- cot/stop2@8 - cot/first: +31.9 [+24.8, +39.5] (n=70)
- json/first - cot/first: -1.4 [-11.9, +9.5] (n=70)
- engine/first - cot/first: -1.4 [-11.9, +9.5] (n=70)
- engine/last - cot/first: +3.3 [-4.8, +11.4] (n=70)
- engine/vote@6 - cot/first: +32.4 [+24.3, +40.5] (n=70)
- engine/stop2@6 - cot/first: +29.0 [+20.5, +37.6] (n=70)
- engine_nomut/first - cot/first: -1.4 [-11.9, +9.5] (n=70)
- engine_nomut/last - cot/first: -1.9 [-13.3, +9.5] (n=70)
- engine_nomut/vote@6 - cot/first: +30.0 [+21.4, +39.0] (n=70)
- engine_nomut/stop2@6 - cot/first: +27.6 [+19.0, +36.2] (n=70)
