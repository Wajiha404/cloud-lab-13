# %% Index the Kaggle zip and reserve two images for the reload demonstration
from collections import Counter
from pathlib import Path
import zipfile, random, io
from PIL import Image, ImageOps, ImageFilter
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import joblib
archive=zipfile.ZipFile("rice.zip")
groups={}
for name in sorted(archive.namelist()):
    if name.lower().endswith((".jpg",".jpeg",".png")):
        groups.setdefault(Path(name).parent.name,[]).append(name)
print("Full archive counts", {k:len(v) for k,v in groups.items()})
rng=random.Random(41)
paths=[]; labels=[]; demonstration=[]
for category,items in sorted(groups.items()):
    sample=rng.sample(items,1002)
    paths.extend(sample[:1000]); labels.extend([category]*1000)
    demonstration.append(sample[-1])
def read_image(name):
    return Image.open(io.BytesIO(archive.read(name))).convert("L")
def features(image):
    gray=ImageOps.grayscale(image).resize((32,32)).filter(ImageFilter.MedianFilter(3))
    return np.asarray(gray,dtype="float32").ravel()/255
fig,axes=plt.subplots(1,len(groups),figsize=(12,3))
for ax,name in zip(axes,demonstration):
    ax.imshow(read_image(name),cmap="gray"); ax.set_title(Path(name).parent.name); ax.axis("off")
fig.tight_layout();fig.savefig("categories.png");plt.show()
X=np.stack([features(read_image(p)) for p in paths])
X0,X_test,y0,y_test=train_test_split(X,labels,test_size=.15,stratify=labels,random_state=41)
X_train,X_val,y_train,y_val=train_test_split(X0,y0,test_size=750,stratify=y0,random_state=41)
print("Training / validation / test",len(X_train),len(X_val),len(X_test))

# %% Train, validate and evaluate a grayscale image classifier
models=[]
for c in [1,10]:
    candidate=make_pipeline(StandardScaler(),SVC(C=c)).fit(X_train,y_train)
    models.append((candidate.score(X_val,y_val),c,candidate))
score,c,model=max(models,key=lambda entry:entry[0])
print("Validation accuracy by C",[(c,s) for s,c,_ in models])
pred=model.predict(X_test)
print("Selected C",c,classification_report(y_test,pred,digits=3))
ConfusionMatrixDisplay.from_predictions(y_test,pred,xticks_rotation=30,cmap="Blues")
plt.tight_layout();plt.savefig("image-confusion.png");plt.show()
joblib.dump(model,"rice-model.joblib")
def predict_image(path, classifier):
    img=Image.open(path); x=features(img); result=classifier.predict([x])[0]
    plt.figure(figsize=(4,4))
    plt.imshow(x.reshape(32,32),cmap="gray");plt.title(result);plt.axis("off")
    plt.savefig(Path(path).stem+"-prediction.png");plt.show();plt.close()
    print(path,result)
for index,name in enumerate(demonstration[:2],1):
    filename=f"example-{index}.png"; read_image(name).save(filename)
    predict_image(filename,joblib.load("rice-model.joblib"))
