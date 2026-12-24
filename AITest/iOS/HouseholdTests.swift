import XCTest

final class HouseholdTests: XCTestCase {
    @MainActor
    private func checkScene(_ app: XCUIApplication, _ phase: String) {
        let hint = app.staticTexts.matching(NSPredicate(format: "label CONTAINS '捏合缩放'")).firstMatch
        guard hint.waitForExistence(timeout: 3) else { return XCTFail("找不到 3D 场景") }
        let screen = app.screenshot().image
        let scale = screen.size.width / app.frame.width * screen.scale
        let rect = CGRect(x: 40, y: hint.frame.minY - 218, width: app.frame.width - 80, height: 198)
        guard let image = screen.cgImage?.cropping(to: rect.applying(.init(scaleX: scale, y: scale))) else {
            return XCTFail("无法取得 3D 渲染区域")
        }
        var pixels = [UInt8](repeating: 0, count: 10000)
        let count = pixels.withUnsafeMutableBytes { buffer in
            let context = CGContext(data: buffer.baseAddress, width: 100, height: 100, bitsPerComponent: 8,
                                    bytesPerRow: 100, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
            context.draw(image, in: CGRect(x: 0, y: 0, width: 100, height: 100))
            return buffer.filter { $0 < 225 }.count
        }
        print("SCENE \(phase): \(count) / 10000")
        XCTAssertGreaterThan(count, 2200, "\(phase) 场景缺失")
    }

    @MainActor
    func testOfflineExampleWithoutPairing() throws {
        #if targetEnvironment(simulator)
        let app = XCUIApplication()
        app.launchEnvironment["IROOM_TEST_OFFLINE"] = "1"
        app.launchArguments = ["-AppleLanguages", "(zh-Hans)"]
        app.launch()
        XCTAssertTrue(app.buttons["扫描房间"].waitForExistence(timeout: 6))
        XCTAssertTrue(app.buttons["连接 Mac 或 NAS"].exists)
        app.buttons["浏览示例家庭"].tap()
        XCTAssertTrue(app.navigationBars["示例家庭"].waitForExistence(timeout: 8))
        app.buttons.matching(NSPredicate(format: "label CONTAINS '找家具或物品'")).firstMatch.tap()
        let field = app.textFields.firstMatch
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        field.tap()
        field.typeText("passport")
        app.buttons["查找"].tap()
        XCTAssertTrue(app.buttons.matching(NSPredicate(format: "label CONTAINS '护照'")).firstMatch
            .waitForExistence(timeout: 5))
        #endif
    }

    @MainActor
    func testFindAndPreview() throws {
        #if targetEnvironment(simulator)
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchEnvironment["IROOM_TEST_URL"] = "http://127.0.0.1:18765"
        app.launchEnvironment["IROOM_TEST_CODE"] = "testOnly"
        app.launchArguments = ["-AppleLanguages", "(zh-Hans)"]
        XCUIDevice.shared.orientation = .portrait
        app.launch()
        let find = app.buttons.matching(NSPredicate(format: "label CONTAINS '找家具或物品'")).firstMatch
        XCTAssertTrue(find.waitForExistence(timeout: 15), "先启动 python3 -m AITest.Integration.demo")
        find.tap()
        let field = app.textFields.firstMatch
        XCTAssertTrue(field.waitForExistence(timeout: 4))
        field.tap()
        field.typeText("passport")
        app.buttons["查找"].tap()
        let path = app.buttons.matching(NSPredicate(format: "label CONTAINS '第二层抽屉' AND label CONTAINS '护照'")).firstMatch
        XCTAssertTrue(path.waitForExistence(timeout: 6))
        path.tap()
        let layout = app.buttons["优化摆放"]
        XCTAssertTrue(layout.waitForExistence(timeout: 4))
        checkScene(app, "home")
        layout.tap()
        let suggest = app.buttons["生成建议"]
        XCTAssertTrue(suggest.waitForExistence(timeout: 5))
        checkScene(app, "layout")
        if app.buttons["应用前的布局"].exists {
            app.buttons["应用前的布局"].tap()
        } else {
            suggest.tap()
        }
        XCTAssertTrue(app.buttons["应用方案"].waitForExistence(timeout: 10))
        app.buttons["当前布局"].tap()
        XCTAssertFalse(app.buttons["应用方案"].isEnabled)
        checkScene(app, "before")
        app.buttons["方案预览"].tap()
        XCTAssertTrue(app.buttons["应用方案"].isEnabled)
        checkScene(app, "after")
        app.buttons["应用方案"].tap()
        XCTAssertTrue(app.buttons["应用方案"].waitForNonExistence(timeout: 5))
        app.buttons["关闭"].tap()
        XCTAssertTrue(find.waitForExistence(timeout: 5))
        checkScene(app, "returned")
        app.buttons.matching(identifier: "管理").firstMatch.tap()
        XCTAssertTrue(app.buttons["添加抽屉或隔层"].waitForExistence(timeout: 4))
        app.buttons["添加抽屉或隔层"].tap()
        app.buttons["手动添加物品"].firstMatch.tap()
        let name = app.textFields["物品名"].firstMatch
        name.tap()
        name.typeText("Adapter")
        app.buttons["保存"].tap()
        XCTAssertTrue(find.waitForExistence(timeout: 6))
        checkScene(app, "inventory")
        find.tap()
        XCTAssertTrue(field.waitForExistence(timeout: 4))
        field.tap()
        field.typeText("Adapter")
        app.buttons["查找"].tap()
        XCTAssertTrue(app.buttons.matching(NSPredicate(format: "label CONTAINS[c] 'adapter'")).firstMatch
            .waitForExistence(timeout: 6))
        #else
        throw XCTSkip("此测试仅连接模拟器的独立测试库")
        #endif
    }
}
