def pairs(d):
    for img in sorted((d/'images').glob('*.png')):
        yield img,d/'gts'/img.name,'external',img.stem.rsplit('_',2)[0],'crop_coordinates_removed'
