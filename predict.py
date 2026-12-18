import argparse
import numpy as np
import rasterio
import tensorflow as tf


def scale_image_to_7(img):
    """
    Reduces an 8-band or 7-band array (C, H, W)
    into 7 normalized physical bands (H, W, 7).
    """
    img = np.nan_to_num(
        img.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if img.shape[0] == 8:
        thermal_band = img[7:8]
    elif img.shape[0] == 7:
        thermal_band = img[6:7]
    else:
        raise ValueError(
            f"Expected 7 or 8 bands, but received {img.shape[0]} bands."
        )

    is_border = np.all(img == 0.0, axis=0, keepdims=True)

    optical = np.where(
        is_border,
        0.0,
        (np.clip(img[:6], -0.05, 1.2) + 0.05) / 1.25
    )

    thermal = np.where(
        is_border | (thermal_band == 0.0),
        0.0,
        np.clip((thermal_band - 273.15) / 55.0, 0.0, 1.0)
    )

    return np.transpose(
        np.concatenate([optical, thermal], axis=0),
        (1, 2, 0)
    ).astype(np.float32)


def unscale_7_to_physical(pred_7, is_border_2d):
    """Reverse-scales predictions into physical values."""

    pred_chw = np.transpose(pred_7, (2, 0, 1))

    optical_phys = (pred_chw[:6] * 1.25) - 0.05
    thermal_phys = (pred_chw[6:7] * 55.0) + 273.15

    unscaled = np.concatenate(
        [optical_phys, thermal_phys],
        axis=0
    )

    return np.where(
        is_border_2d[np.newaxis, :, :],
        0.0,
        unscaled
    ).astype(np.float32)


def fill_clouds(
    cloudy_tif,
    median_tif,
    output_tif,
    model_path="2013_2019_satellite_image_reconstruction_model.keras",
    patch_size=256
):

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    with rasterio.open(cloudy_tif) as c_src, rasterio.open(median_tif) as r_src:

        if c_src.count != 8:
            raise ValueError(
                f"Target image must have 8 bands, got {c_src.count}."
            )

        if r_src.count not in (7, 8):
            raise ValueError(
                f"Seasonal median must have 7 or 8 bands, got {r_src.count}."
            )

        if (c_src.height, c_src.width) != (
            r_src.height, r_src.width
        ):
            raise ValueError(
                f"Spatial grid mismatch: target is "
                f"{(c_src.height, c_src.width)}, "
                f"median is {(r_src.height, r_src.width)}."
            )

        # Validate coordinate reference systems
        if c_src.crs != r_src.crs:
            raise ValueError(
                "Target and seasonal median CRS do not match."
            )

        # Validate geospatial transforms
        if c_src.transform != r_src.transform:
            raise ValueError(
                "Target and seasonal median geospatial transforms do not match."
            )

        cloudy_8 = c_src.read()
        ref_raw = r_src.read()

        profile = c_src.profile.copy()

        _, H, W = cloudy_8.shape

        # Identify border pixels
        is_border = np.all(ref_raw == 0.0, axis=0)

        # Handle QA_PIXEL separately
        qa = cloudy_8[6].astype(np.uint32)

        is_cloud = (
            ((qa & (1 << 3)) != 0) |
            ((qa & (1 << 4)) != 0)
        )

        clear_mask = (
            (~is_cloud) & (~is_border)
        ).astype(np.float32)

        # Convert inputs into seven physical image bands
        cloudy_7 = (
            scale_image_to_7(cloudy_8) *
            clear_mask[..., np.newaxis]
        )

        ref_7 = scale_image_to_7(ref_raw)

        # Pad images to multiples of 256
        pad_h = (patch_size - H % patch_size) % patch_size
        pad_w = (patch_size - W % patch_size) % patch_size

        c_pad = np.pad(
            cloudy_7,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant"
        )

        m_pad = np.pad(
            clear_mask[..., np.newaxis],
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant"
        )

        r_pad = np.pad(
            ref_7,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant"
        )

        pred_pad = np.zeros_like(c_pad)

        # Predict in 256 × 256 patches
        for y in range(0, c_pad.shape[0], patch_size):
            for x in range(0, c_pad.shape[1], patch_size):

                x_in = np.concatenate(
                    [
                        c_pad[y:y+patch_size, x:x+patch_size, :],
                        m_pad[y:y+patch_size, x:x+patch_size, :],
                        r_pad[y:y+patch_size, x:x+patch_size, :]
                    ],
                    axis=-1
                )[np.newaxis, ...]

                prediction = model.predict(
                    x_in,
                    verbose=0
                )[0]

                pred_pad[
                    y:y+patch_size,
                    x:x+patch_size,
                    :
                ] = prediction

        pred_7 = pred_pad[:H, :W, :]

        cloud_hole_mask = (
            is_cloud & (~is_border)
        ).astype(np.float32)[..., np.newaxis]

        # Blend valid observations with reconstructed pixels
        blended_7 = (
            cloudy_7 * clear_mask[..., np.newaxis]
        ) + (
            pred_7 * cloud_hole_mask
        )

        final_7_phys = unscale_7_to_physical(
            blended_7,
            is_border
        )

        # Export reconstructed seven-band GeoTIFF
        profile.update(
            count=7,
            dtype="float32"
        )

        with rasterio.open(output_tif, "w", **profile) as dst:

            dst.write(final_7_phys)

            dst.descriptions = (
                "BLUE",
                "GREEN",
                "RED",
                "NIR",
                "SWIR1",
                "SWIR2",
                "TEMPERATURE"
            )

    print(
        f"Cloud-free 7-band GeoTIFF saved to: {output_tif}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Remove clouds from Nairobi Landsat 8 GeoTIFFs."
    )

    parser.add_argument(
        "--cloudy",
        required=True,
        help="Path to 8-band target Landsat 8 GeoTIFF"
    )

    parser.add_argument(
        "--median",
        required=True,
        help="Path to 7- or 8-band seasonal median GeoTIFF"
    )

    parser.add_argument(
        "--output",
        default="nairobi_reconstructed.tif",
        help="Output GeoTIFF path"
    )

    parser.add_argument(
        "--model",
        default="2013_2019_satellite_image_reconstruction_model.keras",
        help="Path to trained .keras model"
    )

    args = parser.parse_args()

    fill_clouds(
        args.cloudy,
        args.median,
        args.output,
        args.model
    )
