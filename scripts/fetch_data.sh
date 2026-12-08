#!/bin/bash
# Download the datasets of the paper into data/raw/<name>/ (and MiniZinc 2.11 into tools/minizinc).
# Run from the repository root, on a machine with internet access (on a cluster: inside a job if the compute nodes
# have internet, as cluster/driver.sbatch does).  Nothing downloaded is executed, except the MiniZinc binary that
# `oprec mzn-compare` calls (Table 10, top).
#
#   scripts/fetch_data.sh [--no-minizinc]
#
# MovieLens-1M / 10M need no download step: `oprec prepare` fetches them from GroupLens on first use.
# Yahoo! R3 cannot be redistributed: request it from Yahoo! Webscope (dataset R3) and put the training ratings in
# data/raw/yahoo_r3/user.txt and the random-item test ratings in data/raw/yahoo_r3/random.txt (user, item, rating;
# comma- or tab-separated). Book-Crossing comes as R data; converting it needs Rscript with the Matrix package.
set -uo pipefail
cd "$(dirname "$0")/.."
RAW=${OPREC_DATA:-data}/raw
get() {  # url dest
  [ -s "$2" ] && { echo "have $2"; return 0; }
  mkdir -p "$(dirname "$2")"
  curl -sSL --retry 3 -m 3600 -o "$2.part" "$1" && mv "$2.part" "$2" && echo "got $2 ($(du -h "$2" | cut -f1))" || echo "FAILED $1"
}
GR=https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads
get $GR/byGenre/goodreads_interactions_comics_graphic.json.gz $RAW/goodreads/goodreads_interactions_comics_graphic.json.gz
get $GR/byGenre/goodreads_books_comics_graphic.json.gz        $RAW/goodreads/goodreads_books_comics_graphic.json.gz
get $GR/goodreads_book_genres_initial.json.gz                  $RAW/goodreads/goodreads_book_genres_initial.json.gz
get https://zenodo.org/records/18164998/files/KuaiRec.zip      $RAW/kuairec/KuaiRec.zip
get https://www.cs.cornell.edu/~schnabts/mnar/coat.zip         $RAW/coat/coat.zip
HF=https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main
get $HF/benchmark/5core/rating_only/Video_Games.csv            $RAW/amazon_vg/Video_Games.csv
get $HF/raw/meta_categories/meta_Video_Games.jsonl             $RAW/amazon_vg/meta_Video_Games.jsonl
BX=https://raw.githubusercontent.com/mhahsler/recommenderlabBX/master/data
get $BX/BX.rda       $RAW/bookcrossing/BX.rda
get $BX/BXBooks.rda  $RAW/bookcrossing/BXBooks.rda
if [ "${1:-}" != "--no-minizinc" ]; then
  get https://github.com/MiniZinc/MiniZincIDE/releases/download/2.11.0/MiniZincIDE-2.11.0-x86_64-linux-gnu.tgz \
      tools/MiniZincIDE-2.11.0.tgz
  if [ ! -d tools/minizinc ] && [ -s tools/MiniZincIDE-2.11.0.tgz ]; then
    mkdir -p tools/mz_tmp && tar -xzf tools/MiniZincIDE-2.11.0.tgz -C tools/mz_tmp && mv tools/mz_tmp/* tools/minizinc \
      && rmdir tools/mz_tmp
  fi
fi

# unpack
[ -d $RAW/kuairec/KuaiRec ] || [ -d "$RAW/kuairec/KuaiRec 2.0" ] || (cd $RAW/kuairec && unzip -q -o KuaiRec.zip)
[ -d $RAW/coat/coat ] || (cd $RAW/coat && unzip -q -o coat.zip)
[ -s $RAW/yahoo_r3/user.txt ] && [ -s $RAW/yahoo_r3/random.txt ] || \
  echo "NOTE: Yahoo! R3 missing: put user.txt and random.txt in $RAW/yahoo_r3/ (see the header of this script)"

# Book-Crossing: R data -> CSV (the realRatingMatrix stores a dgCMatrix in slot "data")
if [ ! -s $RAW/bookcrossing/ratings.csv ]; then
  if command -v Rscript >/dev/null 2>&1; then
    Rscript --vanilla -e "
      suppressMessages(library(Matrix))
      load('$RAW/bookcrossing/BX.rda'); load('$RAW/bookcrossing/BXBooks.rda')
      objs <- ls()
      m <- get('BX'); d <- tryCatch(m@data, error=function(e) attr(m, 'data'))
      t <- summary(as(d, 'TsparseMatrix'))
      out <- data.frame(user=rownames(d)[t\$i], isbn=colnames(d)[t\$j], rating=t\$x)
      write.csv(out, '$RAW/bookcrossing/ratings.csv', row.names=FALSE)
      b <- get(setdiff(objs, c('BX','m','d','t','out','objs'))[1])
      write.csv(as.data.frame(b), '$RAW/bookcrossing/books.csv', row.names=FALSE)
      cat('Book-Crossing ratings rows:', nrow(out), '\n')"
  else
    echo "NOTE: Rscript not found: Book-Crossing not converted (needed only for Table 16, Book-Crossing rows)"
  fi
fi
ls -la $RAW/* 2>/dev/null | head -60
