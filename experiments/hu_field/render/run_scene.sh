# run_scene.sh STOREURL OUT PARAMSJSON [image]
U="http://localhost:5199/view/?store=$1"; [ -n "$4" ] && U="$U&image=$4"
J=$(python3 -c "import sys;print(open('/home/user/render/scene.js').read().replace('PARAMS', sys.argv[1]))" "$3")
timeout 500 node /home/user/render/shot.mjs "$U" "$2" "$J" 12000 2>&1 | grep -E "js:|pageerror|Error"
