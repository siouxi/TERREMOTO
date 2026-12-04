import argparse
import glob
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import seisbench.data as sbd
from obspy import UTCDateTime, read_events, Catalog
from obspy.clients.fdsn import Client, RoutingClient
from obspy.clients.fdsn.header import FDSNNoDataException

# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------
# URL base del servicio FDSN del SGC (event/dataselect). Confírmala con el SGC
# y ponla aquí; si es None, el script exige --quakeml para los eventos.
FDSN_SGC = None  # p. ej. "http://<servidor-sgc>:8080"

RED = "CM"
FS = 100.0                     # Hz, frecuencia objetivo (la que usa PhaseNet)
ANTES_P = 30.0                 # s antes del primer picado
DESPUES_P = 60.0               # s después del primer picado
PRIORIDAD_CANALES = ["HH", "BH", "EH", "HN"]   # banda ancha primero
REGION = dict(minlatitude=-5, maxlatitude=14, minlongitude=-82, maxlongitude=-66)
FRACCIONES = {"train": 0.7, "dev": 0.1, "test": 0.2}
SEMILLA = 42


# --------------------------------------------------------------------------
# 1. Eventos y picados
# --------------------------------------------------------------------------
def cargar_eventos(args) -> Catalog:
    if args.quakeml:
        cat = Catalog()
        for patron in args.quakeml:
            for f in sorted(glob.glob(patron)):
                cat += read_events(f)
        print(f"{len(cat)} eventos leídos de QuakeML")
        return cat

    if FDSN_SGC is None:
        raise SystemExit(
            "No hay servicio FDSN-event configurado. Pon la URL en FDSN_SGC "
            "o pasa archivos con --quakeml."
        )
    cliente = Client(FDSN_SGC)
    cat = cliente.get_events(
        starttime=UTCDateTime(args.inicio), endtime=UTCDateTime(args.fin),
        minmagnitude=args.mag_min, includearrivals=True, **REGION,
    )
    print(f"{len(cat)} eventos descargados del servicio FDSN")
    return cat


def picados_por_estacion(evento):
    """Devuelve {(net, sta): {"P": UTCDateTime, "S": UTCDateTime}} con picados manuales."""
    origen = evento.preferred_origin() or evento.origins[0]
    picks = {p.resource_id.id: p for p in evento.picks}
    salida = defaultdict(dict)

    for arr in origen.arrivals:
        pick = picks.get(arr.pick_id.id)
        if pick is None:
            continue
        # Solo picados revisados por un analista
        if pick.evaluation_mode is not None and pick.evaluation_mode != "manual":
            continue
        fase = (arr.phase or pick.phase_hint or "").upper()
        fase = "P" if fase.startswith("P") else "S" if fase.startswith("S") else None
        if fase is None:
            continue
        wid = pick.waveform_id
        if wid.network_code != RED:
            continue
        clave = (wid.network_code, wid.station_code)
        salida[clave].setdefault(fase, pick.time)   # primer picado de cada fase
    return origen, salida


# --------------------------------------------------------------------------
# 2. Formas de onda
# --------------------------------------------------------------------------
def descargar_ondas(cliente, net, sta, t0, t1):
    for banda in PRIORIDAD_CANALES:
        try:
            st = cliente.get_waveforms(
                network=net, station=sta, location="*", channel=f"{banda}?",
                starttime=t0, endtime=t1,
            )
        except FDSNNoDataException:
            continue
        except Exception as e:  # servicio caído, timeout, etc.
            print(f"   ! {net}.{sta} {banda}?: {e}")
            continue

        st.merge(fill_value=0)
        # Un solo código de location (el primero disponible)
        loc = st[0].stats.location
        st = st.select(location=loc)
        comps = {tr.stats.channel[-1] for tr in st}
        # Algunas estaciones usan 1/2 en lugar de N/E
        mapa = {"1": "N", "2": "E"}
        for tr in st:
            c = tr.stats.channel[-1]
            if c in mapa:
                tr.stats.channel = tr.stats.channel[:-1] + mapa[c]
        comps = {tr.stats.channel[-1] for tr in st}
        if {"Z", "N", "E"} <= comps:
            return st, banda
    return None, None


def a_matriz(st, t0, n_muestras):
    st = st.copy()
    st.detrend("demean")
    st.taper(0.01)
    st.filter("bandpass", freqmin=1.0, freqmax=45.0, corners=4, zerophase=True)
    st.resample(FS) if st[0].stats.sampling_rate != FS else None
    st.trim(t0, t0 + (n_muestras - 1) / FS, pad=True, fill_value=0)
    datos = np.zeros((3, n_muestras), dtype=np.float32)
    for i, c in enumerate("ZNE"):
        tr = st.select(component=c)[0]
        x = tr.data[:n_muestras]
        datos[i, : len(x)] = x
    return datos


# --------------------------------------------------------------------------
# 3. Construcción del dataset
# --------------------------------------------------------------------------
def regimen(lat, lon, prof_km):
    """Etiqueta tectónica gruesa para evaluar por separado."""
    if prof_km is None:
        return "desconocido"
    if prof_km >= 70 and 6.4 <= lat <= 7.2 and -73.6 <= lon <= -72.6:
        return "nido_bucaramanga"
    if prof_km >= 70:
        return "intermedio"
    if lon < -77.0:
        return "pacifico_subduccion"
    return "cortical"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inicio", default="2018-01-01")
    ap.add_argument("--fin", default="2024-12-31")
    ap.add_argument("--mag-min", type=float, default=2.5)
    ap.add_argument("--quakeml", nargs="*", help="archivos QuakeML con picados")
    ap.add_argument("--salida", default="datos_cm")
    ap.add_argument("--max-eventos", type=int, default=None)
    args = ap.parse_args()

    random.seed(SEMILLA)
    cat = cargar_eventos(args)
    if args.max_eventos:
        cat = Catalog(cat.events[: args.max_eventos])

    # Partición por evento (todas las trazas de un evento van al mismo split)
    ids = [ev.resource_id.id for ev in cat]
    random.shuffle(ids)
    n = len(ids)
    corte1 = int(FRACCIONES["train"] * n)
    corte2 = corte1 + int(FRACCIONES["dev"] * n)
    split_de = {i: "train" for i in ids[:corte1]}
    split_de.update({i: "dev" for i in ids[corte1:corte2]})
    split_de.update({i: "test" for i in ids[corte2:]})

    # El enrutador federado encuentra qué centro de datos sirve la red CM.
    cliente_ondas = Client(FDSN_SGC) if FDSN_SGC else RoutingClient("iris-federator")

    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    n_muestras = int((ANTES_P + DESPUES_P) * FS)
    n_trazas = 0

    with sbd.WaveformDataWriter(out / "metadata.csv", out / "waveforms.hdf5") as writer:
        writer.data_format = {
            "dimension_order": "CW",
            "component_order": "ZNE",
            "measurement": "velocity",
            "unit": "counts",
            "instrument_response": "not restituted",
        }

        for k, ev in enumerate(cat):
            origen, picados = picados_por_estacion(ev)
            if not picados:
                continue
            mag = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
            prof = origen.depth / 1000 if origen.depth is not None else None
            print(f"[{k+1}/{len(cat)}] {origen.time} M{mag.mag if mag else '?'} "
                  f"prof={prof} km, {len(picados)} estaciones")

            for (net, sta), fases in picados.items():
                primero = min(fases.values())
                t0 = primero - ANTES_P
                t1 = t0 + n_muestras / FS + 5          # margen para el filtrado
                st, banda = descargar_ondas(cliente_ondas, net, sta, t0 - 5, t1)
                if st is None:
                    continue
                try:
                    datos = a_matriz(st, t0, n_muestras)
                except Exception as e:
                    print(f"   ! procesando {net}.{sta}: {e}")
                    continue
                if not np.any(datos):
                    continue

                meta = {
                    "trace_name": f"{ev.resource_id.id.split('/')[-1]}_{net}.{sta}",
                    "trace_start_time": str(t0),
                    "trace_sampling_rate_hz": FS,
                    "trace_channel": banda,
                    "trace_p_arrival_sample": (
                        int(round((fases["P"] - t0) * FS)) if "P" in fases else np.nan),
                    "trace_s_arrival_sample": (
                        int(round((fases["S"] - t0) * FS)) if "S" in fases else np.nan),
                    "station_network_code": net,
                    "station_code": sta,
                    "source_id": ev.resource_id.id,
                    "source_origin_time": str(origen.time),
                    "source_latitude_deg": origen.latitude,
                    "source_longitude_deg": origen.longitude,
                    "source_depth_km": prof,
                    "source_magnitude": mag.mag if mag else np.nan,
                    "source_magnitude_type": mag.magnitude_type if mag else None,
                    "regimen": regimen(origen.latitude, origen.longitude, prof),
                    "split": split_de[ev.resource_id.id],
                }
                writer.add_trace(meta, datos)
                n_trazas += 1

    print(f"\nListo: {n_trazas} trazas en {out}/ (metadata.csv + waveforms.hdf5)")


if __name__ == "__main__":
    main()
