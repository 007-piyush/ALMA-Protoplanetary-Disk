"""Upload a FITS file, see the image, measurements, cluster and header."""
import tempfile
from pathlib import Path

import hdbscan
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import normalize

from disk_model import *

HERE = Path(__file__).parent
st.set_page_config(page_title='ALMA Disk Analyzer', layout='wide')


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
if upload is None:
    st.stop()

state, cae = load_models()
try:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'upload.fits'
        path.write_bytes(upload.getvalue())
        raw = load_fits_image(path)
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
