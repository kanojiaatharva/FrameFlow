import s3fs
fs = s3fs.S3FileSystem(anon=True)
files = fs.ls("noaa-goes19/ABI-L1b-RadF/2026/200/12/")
print(files)