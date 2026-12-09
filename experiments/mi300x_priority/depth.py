"""Compare depth snapshots and the two recorded outlier pixels."""
import numpy as np

locations={"courthouse":(16,16,260,232),"university":(15,15,68,16)}

def compare_depth(reference, candidate, scene):
    with np.load(reference) as a,np.load(candidate) as b:
        assert set(a.files)==set(b.files)
        depth_keys=sorted((k for k in a.files if k.endswith("_depth")),key=lambda k:int(k.split("_")[0]))
        parts=[]
        maxima=[]
        pixels_checked={}
        same=True
        for depth in depth_keys:
            arrival=int(depth.split("_")[0])
            frame_list=a[f"{arrival}_frame_indices"]
            assert np.array_equal(frame_list,b[f"{arrival}_frame_indices"])
            base=a[depth].astype(np.float64).reshape(-1,288,512)
            cand=b[depth].astype(np.float64).reshape(base.shape)
            assert np.isfinite(cand).all() and np.isfinite(base).all()
            rel=np.abs(cand-base)/np.maximum(np.abs(base),1e-6)
            same=same and np.array_equal(base,cand)
            f,y,x=np.unravel_index(rel.argmax(),rel.shape)
            maxima.append(dict(arrival=arrival,frame=int(frame_list[f]),pixel=[int(y),int(x)],reference=float(base[f,y,x]),
                               candidate=float(cand[f,y,x]),relative_percent=float(rel[f,y,x]*100)))
            old_arrival,old_frame,old_y,old_x=locations[scene]
            if old_arrival==arrival:
                i=int(np.flatnonzero(frame_list==old_frame)[0])
                pixels_checked=dict(arrival=arrival,frame=old_frame,pixel=[old_y,old_x],
                                    reference=float(base[i,old_y,old_x]),candidate=float(cand[i,old_y,old_x]),
                                    relative_percent=float(rel[i,old_y,old_x]*100))
            parts.append(rel.ravel())
        rel=np.concatenate(parts)
        assert pixels_checked
    report=dict(reference=str(reference),candidate=str(candidate),scene=scene,sampled_frames=int(rel.size/(288*512)),
                depth_identical=same,depth_delta_percent={str(k):float(np.percentile(rel,k))*100 for k in (50,95,99,100)},
                outlier_counts={str(k):int(np.count_nonzero(rel>k/100)) for k in (1,5,10,20)},
                outlier_fraction_percent={str(k):float(np.mean(rel>k/100))*100 for k in (1,5,10,20)},
                worst=max(maxima,key=lambda r:r["relative_percent"]),previous_worst_pixel=pixels_checked)
    return report
