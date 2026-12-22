"""Upload a FITS file, see the image, measurements, cluster and header."""
import tempfile
from pathlib import Path

import hdbscan
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
from scipy import ndimage
from matplotlib.patches import Ellipse
from sklearn.preprocessing import normalize

from disk_model import *

HERE = Path(__file__).parent
st.set_page_config(page_title='ProtoScope', page_icon='🔭', layout='wide')


def crop_to_disk(img, fill=0.92, size=600):
    """Center the disk, make it span `fill` of the frame, resize to the training size."""
    img = np.nan_to_num(img)
    smooth = ndimage.gaussian_filter(img, 3)
    med = np.median(smooth)
    noise = 1.4826 * np.median(np.abs(smooth - med))
    mask = smooth > med + max(3 * noise, 0.005 * (smooth.max() - med))
    labels, n = ndimage.label(mask)
    if n == 0:
        return img, img.shape[1]
    biggest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    ys, xs = np.nonzero(labels == biggest)
    extent = max(np.ptp(ys), np.ptp(xs))
    if extent >= 0.85 * min(img.shape):  # emission already fills the frame
        return img, img.shape[1]
    # never larger than the image itself, so no artificial border is added
    side = min(int(np.ceil(extent / fill)) + 1, min(img.shape))
    y0 = int(np.clip((ys.min() + ys.max() - side) // 2 + 1, 0, img.shape[0] - side))
    x0 = int(np.clip((xs.min() + xs.max() - side) // 2 + 1, 0, img.shape[1] - side))
    cut = img[y0:y0 + side, x0:x0 + side].astype(np.float32)
    t = torch.from_numpy(cut)[None, None]
    return F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False,
                         antialias=True)[0, 0].numpy(), side


def labelled_plot(data, span, header, title, cmap, lo, hi):
    """span = how many original pixels the width of `data` covers."""
    h, w = data.shape
    deg = abs(float(header.get('CDELT2', 0) or 0))
    unit = header.get('BUNIT') or 'unit not stated'
    fig, ax = plt.subplots(figsize=(7, 6))
    extent = None
    if deg:
        step = deg * 3600 * span / w  # arcsec per displayed pixel
        extent = [-w * step / 2, w * step / 2, -h * step / 2, h * step / 2]
    im = ax.imshow(data, origin='lower', cmap=cmap, vmin=lo, vmax=hi, extent=extent)
    axis = 'offset from image center (arcsec)' if deg else 'position (pixels)'
    ax.set_xlabel(f'Horizontal {axis}')
    ax.set_ylabel(f'Vertical {axis}')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.85, label=f'Brightness ({unit})')
    bmaj, bmin = header.get('BMAJ'), header.get('BMIN')
    if deg and bmaj and bmin:
        # FITS position angle is measured from up toward the left
        ax.add_patch(Ellipse((extent[0] * 0.85, extent[2] * 0.85), float(bmin) * 3600,
                             float(bmaj) * 3600, angle=float(header.get('BPA', 0)),
                             color='white'))
    st.pyplot(fig)
    plt.close(fig)


@st.cache_resource
def load_models():
    # joblib files can run code when loaded: only use ones you exported yourself
    state = joblib.load(HERE / 'clustering.joblib')
    cae = DiskAutoEncoder(state['latent_dim'], state['img_size'])
    cae.load_state_dict(torch.load(HERE / 'cae_weights.pt', map_location='cpu', weights_only=True))
    cae.eval()
    return state, cae


st.title('🔭 ProtoScope')
st.markdown('**Explore protoplanetary disks.** Upload a FITS image to view it, measure its '
            'structure and see which known disk pattern it most resembles.')
upload = st.file_uploader('Upload a FITS file', type=['fits', 'fit', 'fts'])
autocrop = st.checkbox('Auto-crop to the disk (turn off for your original training files)', value=True)
fill = st.slider('Disk size in the frame (lower = zoom out)', 0.30, 0.95, 0.75, 0.05,
                 disabled=not autocrop)
if upload is None:
    st.stop()

state, cae = load_models()
try:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'upload.fits'
        path.write_bytes(upload.getvalue())
        raw = load_fits_image(path)
        st.caption(f'{upload.name}: {raw.shape[1]} x {raw.shape[0]} pixels, '
                   f'values {np.nanmin(raw):.3g} to {np.nanmax(raw):.3g}')
        original = raw
        span = raw.shape[1]
        if autocrop:
            raw, span = crop_to_disk(raw, fill=fill)
        with fits.open(path, memmap=False) as hdul:
            header = [{'Keyword': k, 'Value': str(v)} for k, v in hdul[0].header.items()]
    cards = {row['Keyword']: row['Value'] for row in header}
    img = preprocess_image(raw, target_size=state['img_size'])
    with torch.no_grad():
        z = cae.encode(torch.from_numpy(img)[None, None].float()).numpy()
    xy = state['umap'].transform(state['pca'].transform(normalize(z)))
    labels, probs = hdbscan.approximate_predict(state['hdbscan'], xy)
except Exception as e:
    st.error(f'Could not analyze this file: {e}')
    st.stop()

left, right = st.columns(2)
with left:
    cmap = st.selectbox('Color map', ['inferno', 'viridis', 'gray'])
    lo, hi = ZScaleInterval().get_limits(raw)
    target = cards.get('OBJECT') or upload.name
    labelled_plot(raw, span, cards, f'{target}: disk image', cmap, lo, hi)
    note = 'Brighter colors mean stronger emission. The color range is set by ZScale, so the brightest areas may be saturated.'
    if cards.get('BMAJ'):
        note += ' The white ellipse (lower left) is the beam: details smaller than it are not resolved.'
    st.caption(note)
    with st.expander('Full image before cropping'):
        full = np.nan_to_num(original)
        labelled_plot(full, full.shape[1], cards, f'{target}: full image', cmap,
                      full.min(), np.percentile(full, 99.5))

with right:
    c = int(labels[0])
    name = 'Noise (no cluster)' if c < 0 else state['descriptions'].get(c, f'Cluster {c}')
    st.subheader(name)
    st.write(f'Cluster number: {c}. Membership strength: {float(probs[0]):.2f}')
    st.subheader('Morphology')
    st.table([{'Measure': k, 'Value': f'{float(v):.4f}'}
              for k, v in compute_morphological_features(img).items()])

st.subheader('FITS header')
st.dataframe(header)

st.divider()
st.caption('ProtoScope compares your disk with the examples it was trained on. A cluster label '
           'means "looks most similar to", not a confirmed planet. Your file is processed only '
           'for this session.')