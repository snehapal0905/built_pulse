"""Why did Random Forest ensemble v3 not flag this point?  Recomputes the candidate gate at one 10 m pixel (+3x3 around it)."""
import glob, json, os, numpy as np, rasterio
from pyproj import Transformer
_C = {}
M = ['11', '12', '01', '02', '03']

def layers(d, code):
    if code in _C: return _C[code]
    f0 = glob.glob(f'{d}data/*-{code}_P0.tif')
    if not f0: return None
    stem = f0[0][:-7]; BN = json.load(open(d + 'data/bands.json'))
    A = {k: rasterio.open(f'{stem}_{k}.tif') for k in ('P0', 'P1')}
    R = {k: A[k].read().astype(np.float32) for k in A}
    g = lambda k, b: R[k][BN[k].index(b)]
    b0 = np.stack([g('P0', 'b_' + m) for m in M]); b1 = np.stack([g('P1', 'b_' + m) for m in M]); ok = (b0 < 255) & (b1 < 255)
    b0 = np.where(b0 < 255, b0 / 250, np.nan); b1 = np.where(b1 < 255, b1 / 250, np.nan)
    with np.errstate(all='ignore'):
        base = np.nanmedian(b0, 0); rise = np.nanmedian(np.where(ok, b1 - b0, np.nan), 0)
        drise = rise - np.nanmedian(rise); nval = ok.sum(0)
        br = lambda k: (g(k, 'B2') + g(k, 'B3') + g(k, 'B4')) / 3e4
        dbr = br('P1') - br('P0')
    _C[code] = dict(base=base, drise=drise, nval=nval, dbr=dbr, tr=A['P0'].transform)
    return _C[code]

def why(d, code, lon, lat):
    L = layers(d, code)
    if L is None: return dict(text='No satellite data for this village yet (run Random Forest ensemble v3 first).')
    x, y = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform(lon, lat)
    c, r = ~L['tr'] * (x, y); r, c = int(r), int(c)
    sl = (slice(max(r - 1, 0), r + 2), slice(max(c - 1, 0), c + 2))
    base, drise, nval, dbr = (float(np.nanmax(L[k][sl])) if k != 'base' else float(np.nanmin(L[k][sl])) for k in ('base', 'drise', 'nval', 'dbr'))
    reasons = []
    if base >= 0.35: reasons.append(f'it already looked BUILT before (built-probability {base:.2f} >= 0.35), so Random Forest ensemble v3 skips it on purpose')
    if drise < 0.10: reasons.append(f'the satellite built-signal rose only {drise:.2f} (needs >= 0.10) - change too small/hidden under trees for 10 m pixels')
    if nval < 2: reasons.append('too few cloud-free months')
    if not reasons: reasons.append('it passed the checks at this pixel, but the patch was smaller than 3 pixels (300 m2) or the score was below the cut-off - tick "show unflagged candidates"')
    hint = ' Brightness jumped here (+%.3f) - looks like a new roof; the Logistic regression infill branch (Branch B) would catch it.' % dbr if dbr >= 0.03 and base >= 0.35 else ''
    return dict(base=round(base, 2), drise=round(drise, 2), nval=int(nval), dbright=round(dbr, 3), text='Not flagged because ' + '; '.join(reasons) + '.' + hint)
