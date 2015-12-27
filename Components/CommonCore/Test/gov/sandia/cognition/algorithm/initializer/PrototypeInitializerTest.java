/*
 * File:            PrototypeInitializerTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */
package gov.sandia.cognition.algorithm.initializer;

import gov.sandia.cognition.math.matrix.mtj.Vector3;
import java.util.Random;
import static junit.framework.TestCase.assertEquals;
import static junit.framework.TestCase.assertFalse;
import static junit.framework.TestCase.assertNotSame;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Unit tests for class {@link PrototypeInitializer}.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class PrototypeInitializerTest
    extends Object
{
    
    protected Random random = new Random(111111);
    
    /**
     * Creates a new test.
     */
    public PrototypeInitializerTest()
    {
        super();
    }

    /**
     * Test of constructors of class PrototypeInitializer.
     */
    @Test
    public void testConstructors()
    {

        Vector3 prototype = null;
        PrototypeInitializer<Vector3> instance = new PrototypeInitializer<>();
        assertEquals(prototype, instance.getPrototype());
        
        prototype = Vector3.createRandom(this.random);
        instance = new PrototypeInitializer<>(prototype);
        assertEquals(prototype, instance.getPrototype());
        assertNotSame(prototype, instance.getPrototype());
        
        PrototypeInitializer<Vector3> copy = new PrototypeInitializer<>(instance);
        assertEquals(prototype, copy.getPrototype());
        assertNotSame(prototype, instance.getPrototype());
        assertNotSame(instance.getPrototype(), copy.getPrototype());
        
        instance.getPrototype().setX(4.7);
        assertFalse(prototype.equals(instance.getPrototype()));
        assertEquals(prototype, copy.getPrototype());
    }

    /**
     * Test of clone method, of class PrototypeInitializer.
     */
    public void testClone()
    {
        Vector3 prototype = Vector3.createRandom(this.random);
        PrototypeInitializer<Vector3> instance = new PrototypeInitializer<>(prototype);
        PrototypeInitializer<Vector3> clone = instance.clone();
        assertNotNull(clone);
        assertNotSame(instance, clone);
        assertEquals(prototype, clone.getPrototype());
        assertEquals(instance.getPrototype(), clone.getPrototype());
        assertNotSame(prototype, clone.getPrototype());
        assertNotSame(instance.getPrototype(), clone.getPrototype());
    }

    /**
     * Test of create method, of class PrototypeInitializer.
     */
    public void testCreate()
    {
        Vector3 prototype = Vector3.createRandom(this.random);
        PrototypeInitializer<Vector3> instance = new PrototypeInitializer<>(prototype);
        Vector3 created = instance.createInitial(new Object());
        assertEquals(created, prototype);
        assertNotSame(created, instance.getPrototype());
        
        created.setX(-4.2);
        assertFalse(created.equals(instance.getPrototype()));

        instance = new PrototypeInitializer<>((Vector3) null);
        assertNull(instance.createInitial(null));

    }

    /**
     * Test of getPrototype method, of class PrototypeInitializer.
     */
    public void testGetPrototype()
    {
        this.testSetPrototype();
    }

    /**
     * Test of setPrototype method, of class PrototypeInitializer.
     */
    public void testSetPrototype()
    {
        Vector3 prototype = null;
        PrototypeInitializer<Vector3> instance = new PrototypeInitializer<>();
        assertEquals(prototype, instance.getPrototype());
        
        prototype = new Vector3();
        instance.setPrototype(prototype);
        assertEquals(prototype, instance.getPrototype());
        assertNotSame(prototype, instance.getPrototype());
        assertSame(instance.getPrototype(), instance.getPrototype());
        
        prototype = Vector3.createRandom(this.random);
        instance.setPrototype(prototype);
        assertEquals(prototype, instance.getPrototype());
        assertNotSame(prototype, instance.getPrototype());
        assertSame(instance.getPrototype(), instance.getPrototype());
        
        prototype = null;
        instance.setPrototype(prototype);
        assertEquals(prototype, instance.getPrototype());
    }

}
