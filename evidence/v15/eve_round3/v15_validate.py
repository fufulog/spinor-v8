import runpy, re
src = open("v14_validate_old.py").read().replace("from r2lib import *", "from r3lib import *")
exec(compile(src, "old", "exec"), {"__name__": "o"})
src = open("v14_validate_new.py").read().replace("from r2lib import *", "from r3lib import *")
exec(compile(src, "new", "exec"), {"__name__": "n"})
