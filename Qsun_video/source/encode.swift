// encode <frames folder> <music.wav> <out.mp4> <fps>: H.264 + AAC with the encoder of macOS
import AVFoundation; import CoreImage
let a=CommandLine.arguments, fps=Int32(a[4])!, W=1920, H=1080
let files=try FileManager.default.contentsOfDirectory(atPath:a[1]).filter{$0.hasSuffix(".jpg")}.sorted(), out=URL(fileURLWithPath:a[3]); try? FileManager.default.removeItem(at:out)
let w=try AVAssetWriter(outputURL:out,fileType:.mp4); w.shouldOptimizeForNetworkUse=true
let v=AVAssetWriterInput(mediaType:.video,outputSettings:[AVVideoCodecKey:AVVideoCodecType.h264,AVVideoWidthKey:W,AVVideoHeightKey:H,
  AVVideoColorPropertiesKey:[AVVideoColorPrimariesKey:AVVideoColorPrimaries_ITU_R_709_2,AVVideoTransferFunctionKey:AVVideoTransferFunction_ITU_R_709_2,AVVideoYCbCrMatrixKey:AVVideoYCbCrMatrix_ITU_R_709_2],
  AVVideoCompressionPropertiesKey:[AVVideoAverageBitRateKey:7_000_000,AVVideoProfileLevelKey:AVVideoProfileLevelH264HighAutoLevel,AVVideoMaxKeyFrameIntervalKey:60]])
let ad=AVAssetWriterInputPixelBufferAdaptor(assetWriterInput:v,sourcePixelBufferAttributes:[kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_32BGRA,kCVPixelBufferWidthKey as String:W,kCVPixelBufferHeightKey as String:H])
let s=AVAssetWriterInput(mediaType:.audio,outputSettings:[AVFormatIDKey:kAudioFormatMPEG4AAC,AVSampleRateKey:48000,AVNumberOfChannelsKey:2,AVEncoderBitRateKey:192000])
w.add(v); w.add(s)
let asset=AVURLAsset(url:URL(fileURLWithPath:a[2])), r=try AVAssetReader(asset:asset), ro=AVAssetReaderTrackOutput(track:asset.tracks(withMediaType:.audio)[0],outputSettings:[AVFormatIDKey:kAudioFormatLinearPCM,AVLinearPCMBitDepthKey:16,AVLinearPCMIsFloatKey:false,AVLinearPCMIsBigEndianKey:false,AVLinearPCMIsNonInterleaved:false])
r.add(ro); r.startReading(); guard w.startWriting() else { fatalError("\(w.error!)") }; w.startSession(atSourceTime:.zero)
let g=DispatchGroup(), cs=CGColorSpace(name:CGColorSpace.sRGB)!; var i=0
g.enter(); v.requestMediaDataWhenReady(on:DispatchQueue(label:"v")){ while v.isReadyForMoreMediaData { if i==files.count { v.markAsFinished(); g.leave(); return }
  autoreleasepool { var pb:CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil,ad.pixelBufferPool!,&pb); CVPixelBufferLockBaseAddress(pb!,[])
    let c=CGContext(data:CVPixelBufferGetBaseAddress(pb!),width:W,height:H,bitsPerComponent:8,bytesPerRow:CVPixelBufferGetBytesPerRow(pb!),space:cs,bitmapInfo:CGImageAlphaInfo.premultipliedFirst.rawValue|CGBitmapInfo.byteOrder32Little.rawValue)!
    let im=CGImageSourceCreateImageAtIndex(CGImageSourceCreateWithURL(URL(fileURLWithPath:a[1]+"/"+files[i]) as CFURL,nil)!,0,nil)!; c.draw(im,in:CGRect(x:0,y:0,width:W,height:H)); CVPixelBufferUnlockBaseAddress(pb!,[])
    if !ad.append(pb!,withPresentationTime:CMTime(value:CMTimeValue(i),timescale:fps)) { fatalError("\(w.error!)") } }; i+=1 } }
g.enter(); s.requestMediaDataWhenReady(on:DispatchQueue(label:"a")){ while s.isReadyForMoreMediaData { if let b=ro.copyNextSampleBuffer() { s.append(b) } else { s.markAsFinished(); g.leave(); return } } }
g.wait(); let sem=DispatchSemaphore(value:0); w.finishWriting{sem.signal()}; sem.wait(); print(w.status == .completed ? "ok \(files.count) frames" : "failed \(w.error!)")
