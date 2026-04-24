grep "!" main.log
echo "--- Warnings ---"
grep "Warning" main.log | sort | uniq
