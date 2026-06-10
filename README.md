# knn-eigenfaces

PCA eigenfaces on Olivetti, reconstruction, and k-NN recognition.

## Techniques

Covariance eigendecomposition, eigenface basis, projection, custom k-NN classifier.

I flattened the Olivetti faces, subtracted the mean, and built the covariance matrix with `np.cov`. After `eigh`, I kept the top eigenvectors as the eigenface basis, projected images into that space, and reconstructed by projecting back and adding the mean. For recognition I wrote a small k-NN on those projected vectors and swept component count and k on a stratified 80/20 split. When I tried my own photos, reconstruction was poor until I merged them into training and refit PCA.

## Run

```bash
pip install -r requirements.txt
jupyter notebook eigenfaces.ipynb
```

## Results

### Eigenfaces

![eigenfaces grid](docs/eigenfaces_grid.png)

### Reconstruction (low vs high n)

![reconstruction](docs/reconstruction_comparison.png)

### k-NN accuracy (20% hold-out, stratified)

| n (components) | k (neighbors) | accuracy |
|---|---|---|
| 20 | 1 | 0.912 |
| 20 | 3 | 0.863 |
| 20 | 5 | 0.787 |
| 100 | 1 | 0.925 |
| 100 | 3 | 0.887 |
| 100 | 5 | 0.838 |
| 500 | 1 | 0.925 |
| 500 | 3 | 0.887 |
| 500 | 5 | 0.850 |


k=1 usually wins; more components help up to a point.

## Custom photos

`data/face_1.jpg` and `data/face_2.jpg` are outside the Olivetti distribution — reconstruction is poor until you refit PCA with `merged_data` (see notebook).

## Credits

Task idea from [mshamrai](https://github.com/mshamrai).
