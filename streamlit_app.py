import streamlit as st
import numpy as np
import rasterio
from rasterio.windows import from_bounds
import tensorflow as tf
import tempfile
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Nairobi Landsat 8 Cloud Mask Reconstruction",
    layout="wide"
)

st.title("🛰️ Nairobi Landsat 8 Cloud Mask Reconstruction")

st.write(
    "Upload a cloudy or cloud-masked 8-band Landsat 8 GeoTIFF over Nairobi County "
    "and a matching seasonal median composite to reconstruct cloud-occluded areas."
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_unet():
    model = tf.keras.models.load_model(
        "2013_2019_satellite_image_reconstruction_model.keras",
        compile=False
    )

    if isinstance(model.input_shape, list) or tuple(model.input_shape[1:]) != (256, 256, 15):
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}. Expected (None, 256, 256, 15)."
        )

    if isinstance(model.output_shape, list) or tuple(model.output_shape[1:]) != (256, 256, 7):
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}. Expected (None, 256, 256, 7)."
        )

    return model

# --------------------------------------------------
# IMAGE SCALING
# --------------------------------------------------

def scale_image_to_7(img):
    """
    Converts an 8-band image (BLUE, GREEN, RED, NIR, SWIR1, SWIR2, QA_PIXEL, TEMPERATURE)
    or a 7-band image (BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE)
    into 7 normalized physical bands (H, W, 7).
    """
    img = np.nan_to_num(
        img.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    thermal_band = img[7:8] if img.shape[0] == 8 else img[6:7]
    is_border = np.all(img == 0.0, axis=0, keepdims=True)

    optical_scaled = np.where(
        is_border,
        0.0,
        (np.clip(img[:6], -0.05, 1.2) + 0.05) / 1.25
    )

    thermal_scaled = np.where(
        is_border | (thermal_band == 0.0),
        0.0,
        np.clip((thermal_band - 273.15) / 55.0, 0.0, 1.0)
    )

    scaled = np.concatenate([optical_scaled, thermal_scaled], axis=0)
    return np.transpose(scaled, (1, 2, 0)).astype(np.float32)

# --------------------------------------------------
# REVERSE IMAGE SCALING
# --------------------------------------------------

def unscale_7_to_physical(pred_7, is_border_2d):
    optical_bands = (pred_7[:, :, :6] * 1.25) - 0.05
    thermal_band = (pred_7[:, :, 6:7] * 55.0) + 273.15

    physical = np.concatenate([optical_bands, thermal_band], axis=2)
    physical[is_border_2d] = 0.0
    return physical.astype(np.float32)

# --------------------------------------------------
# RGB PREVIEW
# --------------------------------------------------

def to_preview_rgb(seven_band):
    rgb = (seven_band[:, :, [2, 1, 0]] * 1.25) - 0.05
    return np.clip(rgb * 3.5, 0.0, 1.0)

# --------------------------------------------------
# FILE UPLOADERS
# --------------------------------------------------

st.subheader("Input Data")

cloudy_file = st.file_uploader(
    "Input 1: Cloudy or Cloud-Masked Landsat 8 Image (8 bands)",
    type=["tif", "tiff"]
)

median_file = st.file_uploader(
    "Input 2: Clean Seasonal Median Reference (7 or 8 bands)",
    type=["tif", "tiff"]
)

# --------------------------------------------------
# RECONSTRUCTION
# --------------------------------------------------

if st.button("Reconstruct Image", type="primary"):

    try:
        if cloudy_file is None:
            raise ValueError("Please upload the cloudy or cloud-masked Landsat 8 image.")

        if median_file is None:
            raise ValueError("Please upload the clean seasonal median reference.")

        with st.spinner("Aligning grids and reconstructing cloud-occluded areas..."):

            with tempfile.TemporaryDirectory() as temp_dir:
                cloudy_path = os.path.join(temp_dir, "temp_cloudy.tif")
                median_path = os.path.join(temp_dir, "temp_median.tif")
                output_path = os.path.join(temp_dir, "reconstructed_landsat.tif")

                with open(cloudy_path, "wb") as f:
                    f.write(cloudy_file.getvalue())

                with open(median_path, "wb") as f:
                    f.write(median_file.getvalue())

                model = load_unet()

                with rasterio.open(cloudy_path) as c_src, rasterio.open(median_path) as r_src:

                    if c_src.count != 8:
                        raise ValueError(
                            f"The cloudy input must contain exactly 8 bands, got {c_src.count}."
                        )

                    if r_src.count not in [7, 8]:
                        raise ValueError(
                            f"The seasonal median reference must contain 7 or 8 bands, got {r_src.count}."
                        )

                    if c_src.crs != r_src.crs:
                        raise ValueError(
                            f"CRS mismatch: target is {c_src.crs}, median is {r_src.crs}."
                        )

                    if not np.allclose(c_src.res, r_src.res, rtol=1e-4, atol=1e-6):
                        raise ValueError(
                            f"Pixel resolution mismatch: target is {c_src.res}, median is {r_src.res}."
                        )

                    cloudy_raw = np.nan_to_num(
                        c_src.read().astype(np.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0
                    )
                    cloudy_profile = c_src.profile.copy()
                    _, target_h, target_w = cloudy_raw.shape

                    # Automatically align seasonal median to the target's exact bounding box & grid
                    align_window = from_bounds(*c_src.bounds, transform=r_src.transform)
                    ref_raw = np.nan_to_num(
                        r_src.read(
                            window=align_window,
                            out_shape=(r_src.count, target_h, target_w),
                            boundless=True,
                            fill_value=0.0
                        ).astype(np.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0
                    )

                # Identify outside-county borders
                is_border = np.all(ref_raw == 0.0, axis=0)

                # Cloud and cloud-shadow detection (QA_PIXEL is Band 7 -> index 6)
                qa_pixel = cloudy_raw[6].astype(np.uint32)
                qa_cloud = (qa_pixel & (1 << 3)) != 0
                qa_shadow = (qa_pixel & (1 << 4)) != 0

                # Detect pre-masked holes inside Nairobi
                premasked_hole = np.all(cloudy_raw[:6] == 0.0, axis=0) & (~is_border)

                is_cloud = (qa_cloud | qa_shadow | premasked_hole) & (~is_border)
                clear_mask = ((~is_cloud) & (~is_border)).astype(np.float32)

                # Scale input images into 7 normalized bands
                cloudy_7 = scale_image_to_7(cloudy_raw) * clear_mask[:, :, np.newaxis]
                reference_7 = scale_image_to_7(ref_raw)

                # Pad images to multiples of 256
                height, width, _ = cloudy_7.shape
                pad_height = (256 - height % 256) % 256
                pad_width = (256 - width % 256) % 256

                cloudy_padded = np.pad(
                    cloudy_7,
                    ((0, pad_height), (0, pad_width), (0, 0)),
                    mode="constant",
                    constant_values=0
                )

                reference_padded = np.pad(
                    reference_7,
                    ((0, pad_height), (0, pad_width), (0, 0)),
                    mode="constant",
                    constant_values=0
                )

                clear_padded = np.pad(
                    clear_mask,
                    ((0, pad_height), (0, pad_width)),
                    mode="constant",
                    constant_values=0
                )

                # Patch-based prediction
                padded_height, padded_width, _ = cloudy_padded.shape
                reconstructed_padded = np.zeros((padded_height, padded_width, 7), dtype=np.float32)

                for row in range(0, padded_height, 256):
                    for col in range(0, padded_width, 256):
                        cloudy_patch = cloudy_padded[row:row + 256, col:col + 256, :]
                        reference_patch = reference_padded[row:row + 256, col:col + 256, :]
                        clear_patch = clear_padded[row:row + 256, col:col + 256][:, :, np.newaxis]

                        model_input = np.concatenate(
                            [cloudy_patch, clear_patch, reference_patch],
                            axis=2
                        )[np.newaxis, ...]

                        reconstructed_padded[row:row + 256, col:col + 256, :] = model.predict(
                            model_input,
                            verbose=0
                        )[0]

                # Remove padding and blend clear pixels with reconstructed holes
                reconstructed_scaled = reconstructed_padded[:height, :width, :]
                reconstructed_scaled = (
                    cloudy_7 * clear_mask[:, :, np.newaxis]
                ) + (
                    reconstructed_scaled * is_cloud.astype(np.float32)[:, :, np.newaxis]
                )

                # Convert back to physical units
                reconstructed_physical = unscale_7_to_physical(reconstructed_scaled, is_border)

                # Export reconstructed GeoTIFF
                output_profile = cloudy_profile.copy()
                output_profile.update(count=7, dtype="float32")

                with rasterio.open(output_path, "w", **output_profile) as dst:
                    for band in range(7):
                        dst.write(reconstructed_physical[:, :, band], band + 1)

                    band_names = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2", "TEMPERATURE"]
                    for band, name in enumerate(band_names, start=1):
                        dst.set_band_description(band, name)

                with open(output_path, "rb") as f:
                    output_bytes = f.read()

                original_preview = to_preview_rgb(cloudy_7)
                reconstructed_preview = to_preview_rgb(reconstructed_scaled)

            st.success("Image reconstruction completed successfully!")

            col_a, col_b = st.columns(2)

            with col_a:
                st.subheader("Original Cloud-Masked Image")
                st.image(original_preview, caption="Cloud-Masked Input", width="stretch")

            with col_b:
                st.subheader("Reconstructed Landsat 8 Image")
                st.image(reconstructed_preview, caption="AI Reconstructed Output", width="stretch")

            st.download_button(
                label="Download Reconstructed GeoTIFF",
                data=output_bytes,
                file_name="nairobi_landsat_reconstructed.tif",
                mime="image/tiff",
                width="stretch"
            )

    except Exception as e:
        st.error(f"Reconstruction failed: {e}")
