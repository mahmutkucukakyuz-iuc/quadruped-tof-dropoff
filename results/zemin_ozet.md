# Zemin dayaniklilik testi (esikler duz zemin egitiminden, dondurulmus)

| Engebe | Kural | Guvenli durus | Erken | Duz yanlis | YD/m | Kacirma (dusme) |
|---|---|---|---|---|---|---|
| 0 mm | B_fw | 35/60 | 12 | 9/20 | 1.15 | 13 (0) |
| 0 mm | B_fw_k2 | 35/60 | 0 | 0/20 | 0.00 | 25 (0) |
| 0 mm | D_6s | 48/60 | 12 | 9/20 | 1.15 | 0 (0) |
| 0 mm | CUSUM_B | 58/60 | 0 | 0/20 | 0.00 | 2 (0) |
| 0 mm | CUSUM_D | 60/60 | 0 | 0/20 | 0.00 | 0 (0) |
| 3 mm | B_fw | 35/60 | 12 | 8/20 | 1.11 | 13 (0) |
| 3 mm | B_fw_k2 | 40/60 | 0 | 0/20 | 0.00 | 20 (0) |
| 3 mm | D_6s | 48/60 | 12 | 8/20 | 1.11 | 0 (0) |
| 3 mm | CUSUM_B | 60/60 | 0 | 0/20 | 0.00 | 0 (0) |
| 3 mm | CUSUM_D | 60/60 | 0 | 0/20 | 0.00 | 0 (0) |
| 6 mm | B_fw | 40/60 | 11 | 8/20 | 1.07 | 9 (0) |
| 6 mm | B_fw_k2 | 45/60 | 0 | 0/20 | 0.00 | 15 (0) |
| 6 mm | D_6s | 46/60 | 14 | 11/20 | 1.41 | 0 (0) |
| 6 mm | CUSUM_B | 58/60 | 2 | 2/20 | 0.23 | 0 (0) |
| 6 mm | CUSUM_D | 58/60 | 2 | 5/20 | 0.40 | 0 (0) |
| 10 mm | B_fw | 44/60 | 11 | 8/20 | 1.09 | 5 (0) |
| 10 mm | B_fw_k2 | 54/60 | 0 | 0/20 | 0.00 | 6 (0) |
| 10 mm | D_6s | 29/60 | 31 | 16/20 | 2.69 | 0 (0) |
| 10 mm | CUSUM_B | 43/60 | 17 | 8/20 | 1.43 | 0 (0) |
| 10 mm | CUSUM_D | 48/60 | 12 | 7/20 | 1.09 | 0 (0) |

| Engebe | Kural | Tehlikeli: durdu/n | Inilebilir: indi/n | Duz: bosuna/n |
|---|---|---|---|---|
| 0 mm | CUSUM_B_h_bekle | 34/34 | 19/23 | 0/20 |
| 0 mm | CUSUM_D_h | 34/34 | 20/23 | 0/20 |
| 0 mm | CUSUM_D_h_bekle | 34/34 | 20/23 | 0/20 |
| 3 mm | CUSUM_B_h_bekle | 35/35 | 17/23 | 0/20 |
| 3 mm | CUSUM_D_h | 35/35 | 18/23 | 0/20 |
| 3 mm | CUSUM_D_h_bekle | 35/35 | 18/23 | 0/20 |
| 6 mm | CUSUM_B_h_bekle | 34/35 | 15/23 | 0/20 |
| 6 mm | CUSUM_D_h | 31/35 | 16/23 | 0/20 |
| 6 mm | CUSUM_D_h_bekle | 35/35 | 15/23 | 0/20 |
| 10 mm | CUSUM_B_h_bekle | 25/36 | 16/23 | 0/20 |
| 10 mm | CUSUM_D_h | 25/36 | 13/23 | 0/20 |
| 10 mm | CUSUM_D_h_bekle | 29/36 | 11/23 | 0/20 |

| Engebe | ikizsiz | ikiz | ikiz + arka |
|---|---|---|---|
| 0 mm | 14.8 | 5.1 | - | med ikiz -0.2 |
| 3 mm | 14.8 | 6.2 | 7.2 | med ikiz 0.3 |
| 6 mm | 16.3 | 8.4 | 8.1 | med ikiz 0.9 |
| 10 mm | 17.8 | 12.7 | 10.3 | med ikiz 2.0 |

| Rampa | n | acik dongude dustu | CUSUM_D_h sonuclari | CUSUM_D_h_bekle sonuclari |
|---|---|---|---|---|
| 5 deg | 4 | 0 | indi(12), indi(15), indi(13), indi(14) | indi(15), indi(15), indi(16), indi(15) |
| 10 deg | 4 | 0 | indi(18), indi(19), indi(17), indi(17) | indi(23), durdu(24), indi(23), indi(22) |
| 15 deg | 4 | 4 | durdu(25), dustu(20), dustu(21), dustu(21) | durdu(33), durdu(31), durdu(29), durdu(34) |
| 20 deg | 4 | 4 | durdu(30), durdu(24), durdu(29), durdu(25) | durdu(43), durdu(40), durdu(39), durdu(43) |
| 30 deg | 4 | 4 | durdu(34), durdu(50), durdu(36), durdu(34) | durdu(60), durdu(58), durdu(56), durdu(58) |
