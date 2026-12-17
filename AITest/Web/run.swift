// Headless JavaScriptCore bridge; requests are routed to the disposable Python fixture.
import Foundation
import JavaScriptCore

let js = JSContext()!
js.exceptionHandler = { _, error in
    fputs("\(error!)\n\(error!.forProperty("stack")!)\n", stderr)
    exit(1)
}
let exchange: @convention(block) (String) -> String = { line in
    print(line)
    fflush(stdout)
    return readLine()!
}
js.setObject(exchange, forKeyedSubscript: "exchange" as NSString)
for path in ["AITest/Web/dom.js", "web/scene.js", "web/app.js", "AITest/Web/workflow.js"] {
    let url = URL(fileURLWithPath: path)
    js.evaluateScript(try String(contentsOf: url, encoding: .utf8), withSourceURL: url)
}
let result = js.evaluateScript("outcome")!.toString()!
if result != "ok" {
    fputs("\(result)\n", stderr)
    exit(1)
}
