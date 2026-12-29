#   Agustín Laguarda
#   5/9/2019

# Estructura de modelos CIM para GHI 
# GHI = GHIcs (a + b (1-NUB))

## INPUT tiene dos o tres vectores: Kt, Masa de aire, y concentración de O3 en DU
#   GHIcs -> GHI estimados por modelo de cielo claro
#   NUB   >  Nubosidad
def modelo_CIM(GHIcs, NUB, *PAR):
    return GHIcs * ( PAR[0]*(1-NUB) + PAR[1] )
     
