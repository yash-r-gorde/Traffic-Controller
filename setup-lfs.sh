git lfs install
git lfs track "*.mp4"
git lfs track "*.weights"
git add .gitattributes
git add .
git commit -m "Initial commit with Git LFS tracking"
git remote add origin git@github.com:yash-r-gorde/Traffic-Controller.git
git push -u origin main
