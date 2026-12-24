// Run the same fixtures as JavaScriptCore on systems without Apple's frameworks.
const fs = require("node:fs");
const vm = require("node:vm");
const context = vm.createContext({
  exchange(line) {
    fs.writeSync(1, line + "\n");
    const byte = Buffer.alloc(1);
    let reply = "";
    while (fs.readSync(0, byte, 0, 1, null)) {
      if (byte[0] === 10) return reply;
      reply += String.fromCharCode(byte[0]); // Python emits ASCII-escaped JSON.
    }
    throw Error("Fixture closed");
  }
});
for (const file of ["AITest/Web/dom.js", "web/scene.js", "web/app.js", "AITest/Web/workflow.js"])
  vm.runInContext(fs.readFileSync(file, "utf8"), context, { filename: file });
setImmediate(() => {
  const outcome = vm.runInContext("outcome", context);
  if (outcome !== "ok") throw Error(outcome);
});
