# EBSF-Net | Streamlit research demo

This isolated deployment directory uses the existing EBSF-Net implementation and the epoch-27 checkpoint from the research project. No retraining or raw dataset redistribution is required. Existing research artifacts remain unchanged.

## Deploy on Streamlit Community Cloud

1. Sign in to https://share.streamlit.io/ and choose **Create app** > **I have an app**.
2. Select this GitHub repository, branch `main`, entrypoint `deployment/app.py`.
3. In **Advanced settings**, select Python 3.12. In the Secrets field enter:

   ```toml
   CHECKPOINT_FILE_ID = "YOUR_GOOGLE_DRIVE_CHECKPOINT_FILE_ID"
   ```

   Use the ID between `/d/` and `/view` in your existing 15,443,031-byte best model's Google Drive share link. The checkpoint must be accessible to the service at that link. The ID is not committed to GitHub, and access permissions on Drive are not changed by the app. Anyone who already has a link with reader access may still be able to download the file; a Streamlit secret is not a substitute for Drive access control.
4. Click **Deploy** and test with a non-identifiable permitted ISIC sample. The app downloads weights lazily only when the first prediction is requested, checks the exact known size and SHA-256, restores weights only on CPU, and caches the loaded model. It will not retrain.

The dependencies are in `deployment/requirements.txt`; Streamlit's configuration belongs at the repository root in `.streamlit/config.toml`.

## Local run (Python 3.12, Linux/Windows x86-64)

Put the original matching `best_lesion_seg_model.pt` in `deployment/` (the root .gitignore excludes .pt files), then from the repo root:

```bash
python -m pip install -r deployment/requirements.txt
python -m streamlit run deployment/app.py
```

## Verify

From the deployment directory run:

```bash
python -m unittest discover -s tests -v
python smoke_test.py
```

The smoke test needs a local checkpoint or an environment variable CHECKPOINT_FILE_ID and PyTorch. It checks a synthetic forward pass, not accuracy.

## Research reproducibility

Original model classes, exact checkpoint SHA-256, 1,265,825 parameters, bicubic RGB 256x256, strict threshold >0.5, bilinear upsampling before thresholding (align_corners=False), no TTA or post-processing. The original Colab notebook printed its training normalization only to four decimal places. The rounded values in normalization.json are a documented approximation; replace them with unrounded NORM_MEAN and NORM_STD from the same training split before claiming benchmark parity. Reported test scores shown on the sidebar are from the paper, not measured on the current deployment.

## Privacy and limitations

Research prototype only; not a diagnostic device. Use non-identifiable licensed dermoscopy research images. The server processes uploaded images within a Streamlit session. No persistent application database is used. Avoid uploading patient images. Actual PyTorch inference and cloud memory limits must be verified after deployment.
