import laspy, numpy as np

las = laspy.read('file_lidar/test2/laz000960.laz')
cls  = np.array(las.classification, dtype=np.uint8)
nr   = np.array(las.number_of_returns, dtype=np.uint8)
iti  = np.array(las.intensity, dtype=np.float32)
z_   = np.array(las.z, dtype=np.float64)

for c in [1,2,3,4,5,6,7]:
    m = cls == c
    if not np.any(m): continue
    mr_pct = np.sum(nr[m]>1)/np.sum(m)*100
    print(f'class {c}: n={np.sum(m):7,d}  MR%={mr_pct:5.1f}%  mean_int={iti[m].mean():.0f}  z=[{z_[m].min():.1f}, {z_[m].max():.1f}]')

c6m   = cls == 6
c345m = np.isin(cls, [3,4,5])
print(f'\nIntensity edificio mean={iti[c6m].mean():.0f} std={iti[c6m].std():.0f}')
print(f'Intensity veg      mean={iti[c345m].mean():.0f} std={iti[c345m].std():.0f}')
print(f'Multi-return edificio: {np.sum(nr[c6m]>1)/np.sum(c6m)*100:.1f}%')
print(f'Multi-return veg:      {np.sum(nr[c345m]>1)/np.sum(c345m)*100:.1f}%')
