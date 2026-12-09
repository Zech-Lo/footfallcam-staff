// Draws the 1024 px app icon: a person with a name tag inside a green viewfinder.
// Usage: swift make_icon.swift out.png
import AppKit

let S = 1024
let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: S, pixelsHigh: S, bitsPerSample: 8, samplesPerPixel: 4,
                           hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

// Rounded-square background (Apple icon grid: 824 px body, 100 px margin).
let body = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
NSGradient(starting: NSColor(red: 0.04, green: 0.30, blue: 0.27, alpha: 1),
           ending: NSColor(red: 0.09, green: 0.14, blue: 0.20, alpha: 1))!.draw(in: body, angle: -90)

// Viewfinder corners.
let green = NSColor(red: 0.30, green: 0.86, blue: 0.52, alpha: 1)
green.setStroke()
let (lo, hi, arm): (CGFloat, CGFloat, CGFloat) = (232, 792, 120)
for (x, y, dx, dy) in [(lo, lo, 1.0, 1.0), (hi, lo, -1.0, 1.0), (lo, hi, 1.0, -1.0), (hi, hi, -1.0, -1.0)] as [(CGFloat, CGFloat, CGFloat, CGFloat)] {
    let p = NSBezierPath()
    p.lineWidth = 30
    p.lineCapStyle = .round
    p.lineJoinStyle = .round
    p.move(to: NSPoint(x: x, y: y + dy * arm))
    p.line(to: NSPoint(x: x, y: y))
    p.line(to: NSPoint(x: x + dx * arm, y: y))
    p.stroke()
}

// Person: head and shoulders.
NSColor(white: 0.96, alpha: 1).setFill()
NSBezierPath(ovalIn: NSRect(x: 432, y: 545, width: 160, height: 160)).fill()
let torso = NSBezierPath()
torso.move(to: NSPoint(x: 322, y: 300))
torso.curve(to: NSPoint(x: 512, y: 510), controlPoint1: NSPoint(x: 322, y: 450), controlPoint2: NSPoint(x: 400, y: 510))
torso.curve(to: NSPoint(x: 702, y: 300), controlPoint1: NSPoint(x: 624, y: 510), controlPoint2: NSPoint(x: 702, y: 450))
torso.close()
torso.fill()

// Name tag: white card with black bars, like the real one.
let tag = NSRect(x: 540, y: 350, width: 112, height: 72)
NSColor(red: 0.09, green: 0.14, blue: 0.20, alpha: 1).setFill()
NSBezierPath(roundedRect: tag.insetBy(dx: -7, dy: -7), xRadius: 14, yRadius: 14).fill()
NSColor.white.setFill()
NSBezierPath(roundedRect: tag, xRadius: 9, yRadius: 9).fill()
NSColor.black.setFill()
NSBezierPath(rect: NSRect(x: 556, y: 395, width: 80, height: 11)).fill()
NSBezierPath(rect: NSRect(x: 556, y: 368, width: 56, height: 11)).fill()

NSGraphicsContext.current = nil
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
