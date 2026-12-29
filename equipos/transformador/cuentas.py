import math

Sn = 5700000


Uz = 0.07
Vn = 800
Prc = 38500
In = Sn / (1.73 * Vn)
Icc = In / Uz
Rcc = Prc / (Icc * Icc)
# Zcc = Uz * (Vn * Vn) / Sn
# Pcc = Zcc * Icc * Icc
# Pcc = raiz(Prc2 + Plc2)
# Plc = math.sqrt(Pcc * Pcc - Prc * Prc)


print(f"Zcc = {Zcc}Ohm")
print(f"Rcc = {Rcc}Ohm")
