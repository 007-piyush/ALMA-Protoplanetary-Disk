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
from sklearn.preprocessing import normalize

from disk_model import *

HERE = Path(__file__).parent
st.set_page_config(page_title='ALMA Disk Analyzer', layout='wide')


def crop_to_disk(img, fill=0.92, size=600):
    """Center the disk, make it span `fill` of the frame, resize to the training size."""
    img = np.nan_to_num(img)
    smooth = ndimage.gaussian_filter(img, 3)
    med = np.median(smooth)
    noise = 1.4826 * np.median(np.abs(smooth - med))
    mask = smooth > med + max(3 * noise, 0.005 * (smooth.max() - med))
    labels, n = ndimage.label(mask)
    if n == 0:
        return img
    biggest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    ys, xs = np.nonzero(labels == biggest)
    extent = max(np.ptp(ys), np.ptp(xs))
    if extent >= 0.85 * min(img.shape):  # emission already fills the frame
        return img
    # never larger than the image itself, so no artificial border is added
    side = min(int(np.ceil(extent / fill)) + 1, min(img.shape))
    y0 = int(np.clip((ys.min() + ys.max() - side) // 2 + 1, 0, img.shape[0] - side))
    x0 = int(np.clip((xs.min() + xs.max() - side) // 2 + 1, 0, img.shape[1] - side))
    cut = img[y0:y0 + side, x0:x0 + side].astype(np.float32)
    t = torch.from_numpy(cut)[None, None]
    return F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False,
                         antialias=True)[0, 0].numpy()


@st.cache_resource
def load_models():
    # joblib files can run code when loaded: only use ones you exported yourself
    state = joblib.load(HERE / 'clustering.joblib')
    cae = DiskAutoEncoder(state['latent_dim'], state['img_size'])
    cae.load_state_dict(torch.load(HERE / 'cae_weights.pt', map_location='cpu', weights_only=True))
    cae.eval()
    return state, cae


st.title('ALMA Disk Analyzer')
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
        if autocrop:
            raw = crop_to_disk(raw, fill=fill)
        with fits.open(path, memmap=False) as hdul:
            header = [{'Keyword': k, 'Value': str(v)} for k, v in hdul[0].header.items()]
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
    fig, ax = plt.subplots()
    fig.colorbar(ax.imshow(raw, origin='lower', cmap=cmap, vmin=lo, vmax=hi), ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    with st.expander('Full image before cropping'):
        full = np.nan_to_num(original)
        fig, ax = plt.subplots()
        fig.colorbar(ax.imshow(full, origin='lower', cmap=cmap,
                               vmin=full.min(), vmax=np.percentile(full, 99.5)), ax=ax)
        st.pyplot(fig)
        plt.close(fig)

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