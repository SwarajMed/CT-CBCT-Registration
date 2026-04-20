import pydicom
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from scipy.ndimage import shift
import napari


#path of the folder
CT_folder = Path(r"C:\Users\swara\Downloads\Rigid Registration data\Rigid Registration data")

#lists files which end with dcm
files = list(CT_folder.rglob("*.dcm"))

#gives metadata of each slice
slices = [pydicom.dcmread(f) for f in files]

#sorting them in a sequence
slices.sort(key=lambda x: x.ImagePositionPatient[2])

#pixel arrays
volume = np.stack([s.pixel_array for s in slices])

#converting to HU units
slope = slices[0].RescaleSlope
intercept = slices[0].RescaleIntercept
HU_values = np.array(volume)*slope + intercept

pixel_spacing = slices[0].PixelSpacing
slice_thickness = slices[0].SliceThickness
spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]), float(slice_thickness))
origin = [float(x) for x in slices[0].ImagePositionPatient]

CBCT_image = HU_values.copy().astype(np.float64)

#adding noise to ct image to simulate a cbct image
gauss_noise = np.random.normal(loc=0,scale=100,size=HU_values.shape)
poiss_noise = np.random.poisson(lam = 100,size=HU_values.shape).astype(np.float64)
CBCT_image = CBCT_image + gauss_noise + poiss_noise

#blur effect
sitk_image = sitk.GetImageFromArray(CBCT_image)
blur_sitk = sitk.SmoothingRecursiveGaussian(sitk_image, sigma=5)
CBCT_image = sitk.GetArrayFromImage(blur_sitk)

#motion effect
shifted_image = shift(HU_values, shift=(0, 0, 2))  # shift 2 pixels along y-axis
CBCT_image = 0.7 * CBCT_image + 0.3 * shifted_image

#ring artefacts
slices, rows, cols = HU_values.shape
h, k = rows // 2, cols // 2
yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
r = np.sqrt((yy - h)**2 + (xx - k)**2)
radius_1 = 93
radius_2 = 95
ring_mask_2d = ((r <= radius_2) & (r >= radius_1)).astype(float)
ring_mask_3d = np.broadcast_to(ring_mask_2d, (slices, rows, cols))
ring_intensity = 50
CBCT_image = CBCT_image + ring_intensity * ring_mask_3d

# Fixed image
HU_image = sitk.GetImageFromArray(HU_values)
HU_image.SetSpacing(spacing)
HU_image.SetOrigin(origin)
HU_image.SetDirection(tuple(np.eye(3).flatten()))
fixed_image = HU_image

# Moving image
MOV_image = sitk.GetImageFromArray(CBCT_image)
MOV_image.SetSpacing(spacing)
MOV_image.SetOrigin(origin)
MOV_image.SetDirection(tuple(np.eye(3).flatten()))
moving_image = MOV_image

#Simulating misalignment
misalignment = sitk.Euler3DTransform()
size = HU_image.GetSize()
center = HU_image.TransformContinuousIndexToPhysicalPoint([
    size[0]/2, size[1]/2, size[2]/2
])
misalignment.SetCenter(center)
misalignment.SetRotation(np.deg2rad(1), np.deg2rad(-1.5), np.deg2rad(2))
misalignment.SetTranslation((2.0, -3.0, 2.5))

CBCT_transformed = sitk.Resample(
    MOV_image, HU_image, misalignment,
    sitk.sitkLinear, 0.0, moving_image.GetPixelID()
)

#registration
transform = sitk.CenteredTransformInitializer(
       fixed_image, CBCT_transformed
            ,sitk.Euler3DTransform(),
             sitk.CenteredTransformInitializerFilter.GEOMETRY)

numberOfBins = 24
samplingPercentage = 0.10

R = sitk.ImageRegistrationMethod()
R.SetMetricAsMattesMutualInformation(numberOfBins)
R.SetMetricSamplingPercentage(samplingPercentage, sitk.sitkWallClock)
R.SetMetricSamplingStrategy(R.RANDOM)
R.SetOptimizerAsRegularStepGradientDescent(1.0, 0.001, 300)
R.SetInitialTransform(transform)
R.SetInterpolator(sitk.sitkLinear)
final_transform = R.Execute(fixed_image, CBCT_transformed)

Registered_image = sitk.Resample(fixed_image, CBCT_transformed,final_transform,sitk.sitkLinear,0.0,moving_image.GetPixelID())

print(f"Optimizer stop condition: {R.GetOptimizerStopConditionDescription()}")
print(f" Iteration: {R.GetOptimizerIteration()}")

metric = sitk.ImageRegistrationMethod()
metric.SetMetricAsMattesMutualInformation(24)
mi_before = metric.MetricEvaluate(fixed_image, moving_image)
print(f"Metric before:", mi_before)
mi_after = (R.GetMetricValue())
print(f" Metric value:", mi_after)
print(f" Percentage Improvement:", (mi_after - mi_before)/abs(mi_before)*100)

img1 =sitk.GetArrayFromImage(fixed_image)
img2 =sitk.GetArrayFromImage(CBCT_transformed)
img3 =sitk.GetArrayFromImage(Registered_image)

slice_index = 4
fig = plt.figure(figsize = (12,8))

plt.subplot(1,3,1)
plt.imshow(img1[slice_index],cmap='gray')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(img2[slice_index],cmap='gray')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(img3[slice_index],cmap='gray')
plt.axis('off')
plt.show()

diff = img1[slice_index] - img3[slice_index]
plt.imshow(diff, cmap='bwr')
plt.colorbar()
plt.title("Difference")
plt.show()

viewer = napari.Viewer()

# Add volumes with different colors
viewer.add_image(img1,scale=(1,1,1), name='Fixed', colormap='blue', blending='additive')
viewer.add_image(img2,scale=(1,1,1), name='Moving', colormap='green', blending='additive')
viewer.add_image(img3,scale=(1,1,1), name='Registered', colormap='red', blending='additive')

napari.run()

